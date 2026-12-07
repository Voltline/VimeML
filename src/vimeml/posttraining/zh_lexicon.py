"""Lexicon-prompted training and decoding helpers for zh post-training
(docs/zh-CN/zh/training/training-zh-lexicon-plan.md).

Header format (no tokenizer vocabulary change):
    \\x1e + \\x1f.join(words) + \\x1e + context

In SentencePiece zh-unigram-12288, \\x1e (id 38, <0x1E>) and \\x1f (id 39, <0x1F>) are single-byte
pieces outside CONTROL ({4, 5, 6}), so they never merge across boundaries with surrounding Han text
and roundtrip cleanly. Both task search ([2,4]+lex_ctx+[5]+keys+[6]+out+[3]) and LM rescoring
([2]+lex_ctx+candidate) see the exact same prefix. When total length approaches CONTEXT_LENGTH, left
history characters of `context` are trimmed first; if the header alone exceeds `budget`, trailing
matched words are dropped.
"""
from itertools import product
from pathlib import Path
import random

from vimeml.deployment.zh_search import char_spellings
from vimeml.posttraining import zh_slot

LEX_OPEN = "\x1e"
LEX_SEP = "\x1f"
CONTROL = (4, 5, 6)
_INF = 10**9


def clean_text(text):
    """Strip prompt delimiter bytes from raw text/context so natural text never spoofs a header."""
    if LEX_OPEN in text:
        text = text.replace(LEX_OPEN, "")
    if LEX_SEP in text:
        text = text.replace(LEX_SEP, "")
    return text


def format_header(words):
    """Compact header `\\x1e w1 \\x1f w2 \\x1e`, or empty string when no words."""
    clean = [w for w in dict.fromkeys(words) if w]
    if not clean:
        return ""
    return LEX_OPEN + LEX_SEP.join(clean) + LEX_OPEN


def prompt_context(sp, words, context, budget):
    """(full_context, header_token_count, context_chars_removed) fitting `sp.encode(full_context) <= budget`.

    Drops trailing words if the header alone exceeds `budget`, then trims `context` from the left.
    Returns (`""` or trimmed context, 0, ...) if `budget <= 0` or no header fits.
    """
    context = clean_text(context or "")
    words = [clean_text(w) for w in words]
    words = [w for w in dict.fromkeys(words) if w]
    if budget <= 0:
        return "", 0, len(context)

    hdr, hdr_ids = "", []
    while words:
        cand = format_header(words)
        ids = sp.encode(cand)
        if len(ids) <= budget and not any(i in CONTROL for i in ids) and sp.decode(ids) == cand:
            hdr, hdr_ids = cand, ids
            break
        words = words[:-1]

    rem = budget - len(hdr_ids)
    removed = 0
    if rem <= 0:
        removed = len(context)
        return hdr, len(hdr_ids), removed

    ctx_ids = sp.encode(context) if context else []
    while removed < len(context) and (len(ctx_ids) > rem or any(i in CONTROL for i in ctx_ids)):
        removed += 1
        ctx_ids = sp.encode(context[removed:]) if removed < len(context) else []
    return hdr + context[removed:], len(hdr_ids), removed


def word_spellings(syllables):
    """{spelling_string: min_abbreviated_syllables} across full/zh-ch-sh/first-letter choices."""
    opts = []
    for s in syllables:
        o = [(s, 0)]
        if s[:2] in ("zh", "ch", "sh"):
            o.append((s[:2], 1))
        o.append((s[0], 1))
        opts.append(o)
    out = {}
    for parts in product(*opts):
        sp = "".join(p for p, _ in parts)
        ab = sum(a for _, a in parts)
        if sp not in out or ab < out[sp]:
            out[sp] = ab
    return out


def reading_sets(table):
    """(full_syllables, valid_initials) derived from a ReadingTable."""
    full_syls = set(table.syllables)
    all_inits = set()
    for ch in table.characters():
        rs = [r[0] for r, _ in table.words[ch] if len(r) == 1]
        for sp_str, is_init in char_spellings(rs).items():
            if is_init:
                all_inits.add(sp_str)
    return full_syls, all_inits


class LexiconMatcher:
    """Fast keystroke substring matcher against a user lexicon (2-6 Han characters per word)."""

    def __init__(self, entries, full_syls, all_inits):
        self.full_syls = full_syls
        self.all_inits = all_inits
        self.by_sp = {}
        self.max_sp_len = 0
        self.words = {}
        seen_entries = set()
        for word, syllables in entries:
            if not (zh_slot.MIN_LENGTH <= len(word) <= zh_slot.MAX_LENGTH):
                continue
            if not zh_slot.HAN.fullmatch(word) or len(syllables) != len(word):
                continue
            ts = tuple(syllables)
            if (word, ts) in seen_entries:
                continue
            seen_entries.add((word, ts))
            self.words.setdefault(word, ts)
            for sp_str, ab in word_spellings(ts).items():
                self.by_sp.setdefault(sp_str, []).append((word, len(ts), ab))
                if len(sp_str) > self.max_sp_len:
                    self.max_sp_len = len(sp_str)

    @classmethod
    def from_entries(cls, entries, table):
        full_syls, all_inits = reading_sets(table)
        return cls(entries, full_syls, all_inits)

    @classmethod
    def from_userdb(cls, path, table):
        entries = []
        for line in Path(path).read_text("utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            word = parts[0].strip()
            if not word:
                continue
            if len(parts) >= 2 and parts[1].strip():
                syls = parts[1].strip().split()
            else:
                syls = zh_slot.word_reading(table, word, 0.05) or []
            if len(syls) == len(word):
                entries.append((word, syls))
        return cls.from_entries(entries, table)

    def min_abbr_dp(self, keys_clean):
        """(pref, suff) min-abbreviation DP arrays over keys_clean[0..n]."""
        n = len(keys_clean)
        pref = [_INF] * (n + 1)
        pref[0] = 0
        for i in range(n):
            base = pref[i]
            if base >= _INF:
                continue
            for j in range(i + 1, min(n, i + 6) + 1):
                sub = keys_clean[i:j]
                if sub in self.full_syls:
                    if base < pref[j]:
                        pref[j] = base
                elif sub in self.all_inits:
                    if base + 1 < pref[j]:
                        pref[j] = base + 1
        suff = [_INF] * (n + 1)
        suff[n] = 0
        for i in range(n - 1, -1, -1):
            best = _INF
            for j in range(i + 1, min(n, i + 6) + 1):
                sub = keys_clean[i:j]
                if sub in self.full_syls:
                    v = suff[j]
                elif sub in self.all_inits:
                    v = 1 + suff[j]
                else:
                    continue
                if v < best:
                    best = v
            suff[i] = best
        return pref, suff

    def match(self, keys, max_words=6):
        """Match lexicon entries aligned to valid keystroke splits of `keys`, best-first."""
        if not self.by_sp or max_words <= 0:
            return []
        k = keys.replace("'", "")
        n = len(k)
        if n < 2:
            return []
        pref, suff = self.min_abbr_dp(k)
        tot = pref[n]
        found = {}
        if tot >= _INF:
            # Fallback if a typo/foreign syllable breaks full DP: exact full-syllable spellings only.
            for p in range(n):
                for q in range(p + 2, min(n, p + self.max_sp_len) + 1):
                    for word, wlen, ab in self.by_sp.get(k[p:q], ()):
                        if ab == 0:
                            sc = (wlen, q - p, wlen)
                            if word not in found or sc > found[word]:
                                found[word] = sc
        else:
            slack = 0 if tot == 0 else 1
            for p in range(n):
                if pref[p] > tot + slack:
                    continue
                for q in range(p + 2, min(n, p + self.max_sp_len) + 1):
                    if suff[q] > tot + slack:
                        continue
                    entries = self.by_sp.get(k[p:q])
                    if not entries:
                        continue
                    for word, wlen, ab in entries:
                        if tot == 0 and ab != 0:
                            continue
                        if pref[p] + ab + suff[q] <= tot + slack:
                            sc = (wlen - ab, q - p, wlen)
                            if word not in found or sc > found[word]:
                                found[word] = sc
        ranked = sorted(found.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][2], kv[0]))
        return [w for w, _ in ranked[:max_words]]


def _unit_matches(syllable, unit):
    return unit == syllable or unit == syllable[0] or (syllable[:2] in ("zh", "ch", "sh") and unit == syllable[:2])


class DistractorBank:
    """In-memory training bank of 2-6 Han words excluding all held-out evaluation words."""

    def __init__(self, table, lexicon_data):
        self.eval_words = frozenset(
            {w for c in lexicon_data["classes"].values() for w, _, _ in c["eval"]}
            | {n for n, _ in lexicon_data["names"]["eval"]}
        )
        by_syls = {}
        by_inits = {}

        def add(word, syls):
            if not (zh_slot.MIN_LENGTH <= len(word) <= zh_slot.MAX_LENGTH):
                return
            if not zh_slot.HAN.fullmatch(word):
                return
            if self.is_heldout(word):
                return
            ts = tuple(syls)
            if len(ts) != len(word):
                return
            by_syls.setdefault(ts, set()).add(word)
            by_inits.setdefault("".join(s[0] for s in ts), set()).add((word, ts))

        for word, (syls, _) in table.best.items():
            add(word, syls)
        for cls_data in lexicon_data["classes"].values():
            for tier in ("common", "rare"):
                for word, reading in cls_data[tier]:
                    add(word, reading.split())

        self.by_syls = {k: sorted(v) for k, v in by_syls.items()}
        self.by_inits = {k: sorted(v) for k, v in by_inits.items()}

    def is_heldout(self, word):
        """True if `word` belongs to the held-out evaluation classes/names or the 10% eval hash split."""
        return word in self.eval_words or zh_slot.is_eval(word)

    def draw_for_units(self, rng, units, is_full_kind, avoid_text, avoid_words, k):
        """Draw up to k keystroke-compatible distractors absent from `avoid_text` and `avoid_words`."""
        if k <= 0 or len(units) < 2:
            return []
        m = len(units)
        exact_pool, init_pool = set(), set()
        for i in range(m):
            for j in range(i + 2, min(m, i + 6) + 1):
                sl = tuple(units[i:j])
                for w in self.by_syls.get(sl, ()):
                    if w not in avoid_words and w not in avoid_text:
                        exact_pool.add(w)
                if not is_full_kind:
                    bucket = self.by_inits.get("".join(u[0] for u in sl), ())
                    if bucket:
                        probes = bucket if len(bucket) <= 48 else rng.sample(bucket, 48)
                        for w, ts in probes:
                            if w not in avoid_words and w not in avoid_text and all(
                                _unit_matches(s, u) for s, u in zip(ts, sl)
                            ):
                                if ts == sl:
                                    exact_pool.add(w)
                                else:
                                    init_pool.add(w)
        exact_list = sorted(exact_pool)
        init_list = sorted(init_pool - exact_pool)
        rng.shuffle(exact_list)
        rng.shuffle(init_list)
        picked = exact_list[:k]
        if len(picked) < k:
            picked += init_list[:k - len(picked)]
        return picked

    def draw_for_syllables(self, rng, syllables, allow_initials, avoid_text, avoid_words, k):
        """Draw up to k distractors matching spans of `syllables` (exact homophones, optionally initial-bucket)."""
        if k <= 0 or len(syllables) < 2:
            return []
        m = len(syllables)
        exact_pool, init_pool = set(), set()
        for i in range(m):
            for j in range(i + 2, min(m, i + 6) + 1):
                sl = tuple(syllables[i:j])
                if "" in sl:
                    break
                for w in self.by_syls.get(sl, ()):
                    if w not in avoid_words and w not in avoid_text:
                        exact_pool.add(w)
                if allow_initials:
                    bucket = self.by_inits.get("".join(s[0] for s in sl), ())
                    if bucket:
                        probes = bucket if len(bucket) <= 32 else rng.sample(bucket, 32)
                        for w, ts in probes:
                            if w not in avoid_words and w not in avoid_text and ts != sl:
                                init_pool.add(w)
        exact_list = sorted(exact_pool)
        init_list = sorted(init_pool - exact_pool)
        rng.shuffle(exact_list)
        rng.shuffle(init_list)
        picked = exact_list[:k]
        if len(picked) < k:
            picked += init_list[:k - len(picked)]
        return picked


def _sorted_homophones(table, syls):
    same = []
    for cand, entries in table.words.items():
        if len(cand) != len(syls) or not zh_slot.HAN.fullmatch(cand):
            continue
        wt = max((w for r, w in entries if tuple(r) == syls), default=None)
        if wt is not None:
            same.append((wt, cand))
    same.sort(key=lambda x: (-x[0], x[1]))
    return [c for _, c in same]


def build_newword_userdb(records, table, lexicon_data, total_words=1000, seed="zh-lex-newword-userdb-v1"):
    """Build a realistic 1,000-word development user lexicon for `ime-pinyin-zh-newword-v1`."""
    words = {}
    targets = 0
    for rec in records:
        if rec.get("subset") != "a":
            continue
        full_syls = rec["full_pinyin"].split()
        for slot in rec["slots"]:
            w = slot["word"]
            rd = " ".join(full_syls[slot["start"]:slot["end"]])
            if w not in words:
                words[w] = rd
                targets += 1

    o_noise = 0
    o_words = set()
    for rec in records:
        if rec.get("subset") != "o":
            continue
        for w_obj in rec["words"]:
            txt = w_obj["text"]
            syls = tuple(w_obj["pinyin"])
            if len(txt) < 2 or not zh_slot.HAN.fullmatch(txt):
                continue
            o_words.add(txt)
            same = _sorted_homophones(table, syls)
            first = same[0] if same else None
            other = next((cand for cand in same if cand != txt and cand != first), None)
            if other and other not in words:
                words[other] = " ".join(syls)
                o_noise += 1

    eval_pool = []
    for cls_data in lexicon_data["classes"].values():
        for w, rd, _ in cls_data["eval"]:
            eval_pool.append((w, rd))
    for w, rd in lexicon_data["names"]["eval"]:
        eval_pool.append((w, rd))
    eval_pool = sorted(set(eval_pool))
    random.Random(seed).shuffle(eval_pool)
    fillers = 0
    for w, rd in eval_pool:
        if len(words) >= total_words:
            break
        if w not in words and w not in o_words:
            words[w] = rd
            fillers += 1

    rows = sorted(words.items())
    stats = {"total": len(rows), "targets": targets, "o_homophones": o_noise, "eval_fillers": fillers}
    return rows, stats


def build_colloq_userdbs(records, table):
    """Mirror scripts/zh/vime_sim/lexicon_sets.py over development records using ReadingTable."""
    seen = {}
    for rec in records:
        for w_obj in rec["words"]:
            txt = w_obj["text"]
            if len(txt) >= 2 and zh_slot.HAN.fullmatch(txt):
                seen.setdefault((txt, tuple(w_obj["pinyin"])), w_obj.get("full_input", ""))
    hit, noise = {}, {}
    for txt, syls in sorted(seen):
        same = _sorted_homophones(table, syls)
        first = same[0] if same else None
        rd = " ".join(syls)
        if first != txt:
            hit.setdefault(txt, rd)
        other = next((cand for cand in same if cand != txt and cand != first), None)
        if other is not None:
            noise.setdefault(other, rd)
    stats = {"target_words": len(seen), "hit": len(hit), "noise": len(noise)}
    return sorted(hit.items()), sorted(noise.items()), stats
