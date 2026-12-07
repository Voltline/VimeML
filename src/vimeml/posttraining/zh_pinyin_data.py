"""Build the pinyin-conditioned stores for the zh three-task model (stage 1).

Selection
    train: web/review documents in P1 (zh13 pools.json, label zh-v13-pool) outside the
    memorization probe, plus LCCC train utterances; without pools_path (export-r2, which has
    neither pools nor the probe) every train document is eligible, and a missing LCCC file
    is skipped; validation: every export validation
    document and LCCC validation utterance. u = doc_hash(label, id) / 2**64 (chat key
    "lccc/<dialogue>/<turn>"): u < plain_fraction -> plain, the next pinyin_fraction ->
    pinyin. Disjoint documents feed the two, so no paragraph is in both. chat_pinyin_repeats
    (default 1) gives each train chat utterance that many pinyin samples, seeds "<key>#r".

Stores (one directory each under output_dir)
    plain     BOS + paragraph + EOS cut into <=128-token windows, every target supervised
              (first = 1); windows shorter than plain_minimum_tokens are dropped
    full, mixed, initials, error
              [2,4]+context+[5]+keys+[6]+output+[3], first = index of the first output
              token; one sample per simplified paragraph or utterance, kind drawn from
              kind_weights (a paragraph holding a listed misreading becomes an error
              sample around it with listed_boost_probability)

Typo mode (mode = "typo", configs/zh/data-zh-pinyin-typo.toml)
    one store, typo: the same documents and paragraphs as the pinyin stores of the same label
    and fractions (plain documents are skipped), each paragraph a full (typo.full_share) or
    mixed sample whose keys carry one or two keyboard typos (zh_typo), the output still the
    correct text. Seeds "<key>#typo", so the pinyin samples of the same paragraphs are not
    reproduced. Layout and format as the other pinyin stores.

Slot mode (mode = "slot", configs/zh/data-zh-slot-*.toml; training-zh-newword-plan.md)
    stores plain, full, mixed, initials: the documents of the store of the same label and fractions,
    simplified only, narrowed to slot.document_share by doc_hash(label/slot, id); seeds "<key>#slot".
    A paragraph enters only if it holds a slot (zh_slot); with slot_probability up to max_slots slot words
    are replaced by lexicon draws (every occurrence, forced readings), then a plain document's paragraph is
    cut into windows and a pinyin document's paragraph gives one full / mixed / initials sample (kind_weights
    without error) whose output holds a slot occurrence. mode = "slot-count" (count()) counts slot words
    over the same documents for zh_slot.build_lexicon.

Files per store and split: {split}.tokens.bin (<u2), {split}.offsets.bin (<u8, count+1),
{split}.first.bin (u1). Every random choice comes from random.Random(doc_hash(label/rng,
id)), and parts are merged in job order, so a rebuild with the same inputs and library
versions is byte-identical.
"""
from array import array
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
from pathlib import Path
import random
import re
import shutil
import time

import numpy as np

from vimeml.posttraining.zh_pinyin import CONTROL, HAN_RUN, KINDS, Pinyin, encode
from vimeml.posttraining import zh_lexicon
from vimeml.posttraining import zh_slot
from vimeml.posttraining.zh_typo import add_typos, full_pinyin
from vimeml.tokenizer.encode_zh13 import clean_paragraphs, doc_hash
from vimeml.tokenizer.zh13 import META_SPACE, sha256, write_json

FORMAT = "vimeml_zh_pinyin_v1"
STORES = ("plain",) + KINDS
TYPO_STORES = ("typo",)
SLOT_STORES = ("plain", "full", "mixed", "initials")
SLOT_KINDS = ("full", "mixed", "initials")
LEXICON_STORES = SLOT_STORES
SPLITS = ("train", "validation")
PARTNER_CLASSES = ("PER", "LOC", "ORG")
PARTNER_BUFFER = 256
PARTNER_SENT = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
REUSE_REDRAWS = 8

_state = {}


def _reuse_mode(config):
    return config.get("mode") == "slot" and bool(config.get("slot", {}).get("reuse"))


def _eval_word_map(data):
    words = {w for c in data["classes"].values() for w, _, _ in c["eval"]} | {
        n for n, _ in data["names"]["eval"]
    }
    by_len = {}
    for w in words:
        by_len.setdefault(len(w), set()).add(w)
    return frozenset(words), {k: frozenset(v) for k, v in by_len.items()}


def _has_heldout(text, by_len):
    n = len(text)
    for length, words in by_len.items():
        if length <= n:
            for i in range(n - length + 1):
                if text[i:i + length] in words:
                    return True
    return False


def _replace_spans(text, spans, new_word, syllables):
    out, forced, occs, shift, last = [], [], [], 0, 0
    for a, b in spans:
        out.append(text[last:a])
        out.append(new_word)
        start = a + shift
        end = start + len(new_word)
        forced.append((start, end, list(syllables)))
        occs.append((start, end))
        shift += len(new_word) - (b - a)
        last = b
    out.append(text[last:])
    return "".join(out), forced, occs


def _extract_partner_sentences(paragraph, candidates, table, eval_by_len):
    """[(cls, (sent_with_punct, word, local_spans))] eligible from one training paragraph."""
    out = []
    for m in PARTNER_SENT.finditer(paragraph):
        s0, s1 = m.start(), m.end()
        raw = m.group()
        ltrim = len(raw) - len(raw.lstrip())
        rtrim = len(raw) - len(raw.rstrip())
        s0 += ltrim
        s1 -= rtrim
        sent = paragraph[s0:s1]
        if not (4 <= len(sent) <= 72) or _has_heldout(sent, eval_by_len):
            continue
        if any(table.segment(hm.group()) is None for hm in HAN_RUN.finditer(sent)):
            continue
        sent_punct = sent if sent[-1] in "。！？!?；;" else sent + "。"
        for word, cls, spans in candidates:
            inside = [(a - s0, b - s0) for a, b in spans if s0 <= a and b <= s1]
            if inside and len(inside) == sent.count(word):
                out.append((cls, (sent_punct, word, tuple(inside))))
    return out


def _seed_partners(config):
    """Seed train-only partner buffers deterministically from leading train jobs so builds do not depend on worker count."""
    allowed = _state["reuse_classes"]
    bufs = {c: [] for c in allowed}
    export = config.get("_export_dir")
    if not export:
        return bufs
    table = _state["pinyin"].table
    common = _state["lexicon"].common_nouns
    eval_by_len = _state["reuse_eval_by_len"]
    for job in jobs(export, "train", config["row_groups_per_job"], max_groups=2)[:2]:
        if all(len(v) >= PARTNER_BUFFER for v in bufs.values()):
            break
        for _, _, _, paragraphs in _slot_selected(job, Counter(), "slot"):
            for paragraph in paragraphs:
                if _has_heldout(paragraph, eval_by_len):
                    continue
                found = zh_slot.find_slots(paragraph, table, common)
                cands = [c for c in zh_slot.groups(paragraph, found) if c[1] in allowed]
                if not cands:
                    continue
                for cls, item in _extract_partner_sentences(paragraph, cands, table, eval_by_len):
                    if len(bufs[cls]) < PARTNER_BUFFER:
                        bufs[cls].append(item)
            if all(len(v) >= PARTNER_BUFFER for v in bufs.values()):
                break
    return bufs


def source_of(path):
    name = Path(path).name
    return "chat" if name.startswith("chat-") else "review" if name.startswith("review-") else "web"


def jobs(export, split, per_job, max_groups=0):
    import pyarrow.parquet as pq
    directory = Path(export) / split
    files = (sorted(directory.glob("web-*.parquet")) + sorted(directory.glob("review-*.parquet"))
             + [p for p in [directory / f"chat-lccc-{split}.parquet"] if p.exists()])
    out = []
    for path in files:
        groups = pq.ParquetFile(path).metadata.num_row_groups
        groups = min(groups, max_groups) if max_groups else groups
        for start in range(0, groups, per_job):
            out.append({"path": str(path), "split": split, "groups": [start, min(groups, start + per_job)],
                        "name": f"{split}-{path.stem}-{start:04d}"})
    return out


def stores_of(config):
    mode = config.get("mode")
    if mode == "typo":
        return TYPO_STORES
    if mode in ("slot", "slot-count", "lexicon"):
        return SLOT_STORES
    return STORES


def _init(config):
    import sentencepiece as spm
    _state["config"] = config
    _state["pinyin"] = Pinyin(config["sample"], config["readings"])
    _state["sp"] = spm.SentencePieceProcessor(model_file=config["tokenizer"])
    _state["pools"] = json.loads(Path(config["pools_path"]).read_text("utf-8")) if config.get("pools_path") else None
    mode = config.get("mode")
    if mode in ("slot", "lexicon"):
        data = json.loads(Path(config[mode]["lexicon"]).read_text("utf-8"))
        _state["lexicon"] = zh_slot.SlotLexicon(data, "train", config[mode]["rare_share"])
        if _reuse_mode(config):
            _state["reuse_classes"] = frozenset(config["slot"].get("classes", PARTNER_CLASSES))
            eval_words, eval_by_len = _eval_word_map(data)
            _state["lexicon"].names.exclude = _state["lexicon"].names.exclude | eval_words
            _state["reuse_eval_by_len"] = eval_by_len
            _state["reuse_seed_partners"] = _seed_partners(config)
        elif mode == "lexicon":
            _state["distractors"] = zh_lexicon.DistractorBank(_state["pinyin"].table, data)
            _state["lexicon"].names.exclude = _state["lexicon"].names.exclude | _state["distractors"].eval_words
    if mode in ("slot", "slot-count", "lexicon"):
        zh_slot.posseg("初始化")


class Part:
    def __init__(self, stores=STORES):
        self.stores = stores
        self.tokens = {s: array("H") for s in stores}
        self.lengths = {s: array("B") for s in stores}
        self.first = {s: array("B") for s in stores}

    def add(self, store, ids, first):
        if not (2 <= len(ids) <= 129 and 1 <= first < len(ids)):
            raise ValueError("Malformed sample")
        self.tokens[store].extend(ids)
        self.lengths[store].append(len(ids))
        self.first[store].append(first)

    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for store in self.stores:
            np.asarray(self.tokens[store], dtype="<u2").tofile(directory / f"{store}.tokens.bin")
            np.asarray(self.lengths[store], dtype="u1").tofile(directory / f"{store}.lengths.bin")
            np.asarray(self.first[store], dtype="u1").tofile(directory / f"{store}.first.bin")


def _plain(part, stats, sp, text, minimum):
    ids = [2] + sp.encode(text) + [3]
    for start in range(0, len(ids), 128):
        window = ids[start:start + 128]
        if len(window) < minimum:
            stats["plain_short_windows"] += 1
            continue
        part.add("plain", window, 1)
        stats["plain_tokens"] += len(window)


def _pinyin(part, stats, rng, text):
    config, pinyin, sp = _state["config"], _state["pinyin"], _state["sp"]
    weights = config["sample"]["kind_weights"]
    require, kind = None, None
    hit = pinyin.misread_pattern.search(text)
    if hit and rng.random() < config["listed_boost_probability"]:
        require, kind = hit.span(), "error"
    else:
        kind = rng.choices(KINDS, weights=[weights[k] for k in KINDS])[0]
    sample = pinyin.sample(rng, text, kind, require)
    if sample is None:
        stats[f"skip_{kind}"] += 1
        return
    context, keys, output, info = sample
    encoded = encode(sp, context, keys, output)
    if encoded is None:
        stats[f"skip_encode_{kind}"] += 1
        return
    ids, first, removed = encoded
    part.add(kind, ids, first)
    prefix = f"{kind}_"
    stats[prefix + "tokens"] += len(ids)
    stats[prefix + "output_chars"] += len(output)
    stats[prefix + "output_tokens"] += len(ids) - first - 1
    stats[prefix + "key_tokens"] += first - ids.index(5) - 2
    stats[prefix + "context_tokens"] += ids.index(5) - 2
    stats[prefix + "empty_context"] += ids.index(5) == 2
    stats[prefix + "apostrophes"] += "'" in keys
    stats[prefix + "context_trimmed"] += removed > 0
    for name in info.get("errors", ()):
        stats[f"error_source_{name}"] += 1
    if kind == "error":
        stats[f"error_base_{info['base']}"] += 1
        stats[f"error_count_{len(info['errors'])}"] += 1


def _typo(part, stats, rng, text):
    config, pinyin, sp = _state["config"], _state["pinyin"], _state["sp"]
    typo = config["typo"]
    base = "full" if rng.random() < typo["full_share"] else "mixed"
    sample = pinyin.sample(rng, text, base)
    if sample is None:
        stats[f"skip_{base}"] += 1
        return
    context, keys, output, info = sample
    edited = add_typos(rng, keys, info["units"], typo)
    if edited is None:
        stats["skip_typo_edit"] += 1
        return
    keys, edits = edited
    encoded = encode(sp, context, keys, output)
    if encoded is None:
        stats["skip_encode_typo"] += 1
        return
    ids, first, removed = encoded
    part.add("typo", ids, first)
    stats["typo_tokens"] += len(ids)
    stats["typo_output_chars"] += len(output)
    stats["typo_output_tokens"] += len(ids) - first - 1
    stats["typo_context_tokens"] += ids.index(5) - 2
    stats["typo_empty_context"] += ids.index(5) == 2
    stats["typo_context_trimmed"] += removed > 0
    stats[f"typo_base_{base}"] += 1
    stats[f"typo_count_{len(edits)}"] += 1
    for edit in edits:
        stats[f"typo_edit_{edit}"] += 1
    if base == "full":
        stats["typo_full_valid_pinyin" if full_pinyin(keys, pinyin.valid) else "typo_full_invalid_pinyin"] += 1


def _slot(part, stats, rng, text, plain):
    """One slot-store paragraph: tag slots, replace with slot_probability, then a plain paragraph (cut into
    windows) or one full / mixed / initials sample whose output holds a slot occurrence."""
    config, pinyin, sp, lexicon = _state["config"], _state["pinyin"], _state["sp"], _state["lexicon"]
    slot = config["slot"]
    found = zh_slot.find_slots(text, pinyin.table, lexicon.common_nouns, stats)
    for item in found:
        stats[f"slot_found_{item.cls}"] += 1
    candidates = zh_slot.groups(text, found, stats)
    if not candidates:
        stats["slot_paragraphs_without_slot"] += 1
        return
    replaced = zh_slot.replace(rng, text, candidates, lexicon, slot["max_slots"]) \
        if rng.random() < slot["slot_probability"] else None
    if replaced is None:
        new, forced, replaced_words = text, (), []
        occurrences = [(a, b, i) for i, (_, _, spans) in enumerate(candidates) for a, b in spans]
    else:
        new, forced, occurrences, replaced_words = replaced
    tag = "replaced" if replaced_words else "original"
    if plain:
        before = len(part.lengths["plain"])
        _plain(part, stats, sp, new, config["plain_minimum_tokens"])
        if len(part.lengths["plain"]) > before:
            stats[f"slot_plain_{tag}_paragraphs"] += 1
            for cls, tier, _, _ in replaced_words:
                stats[f"slot_replaced_{cls}_{tier}"] += 1
        return
    weights = config["sample"]["kind_weights"]
    kind = rng.choices(SLOT_KINDS, weights=[weights[k] for k in SLOT_KINDS])[0]
    start, end, index = rng.choice(occurrences)
    sample = pinyin.sample(rng, new, kind, (start, end), forced)
    if sample is None:
        stats[f"skip_{kind}"] += 1
        return
    context, keys, output, info = sample
    encoded = encode(sp, context, keys, output)
    if encoded is None:
        stats[f"skip_encode_{kind}"] += 1
        return
    ids, first, removed = encoded
    part.add(kind, ids, first)
    stats[f"slot_{kind}_{tag}"] += 1
    prefix = f"{kind}_"
    stats[prefix + "tokens"] += len(ids)
    stats[prefix + "output_chars"] += len(output)
    stats[prefix + "context_tokens"] += ids.index(5) - 2
    stats[prefix + "empty_context"] += ids.index(5) == 2
    stats[prefix + "context_trimmed"] += removed > 0
    for cls, tier, _, word in replaced_words:
        stats[f"slot_replaced_{cls}_{tier}"] += 1
        if word in output and word in context[removed:]:
            stats["slot_context_reuse"] += 1


def _slot_reuse(part, stats, rng, text, plain, partner_buf, is_train):
    """Slot reuse sample: replace PER/LOC/ORG and supervise only tokens strictly after the first occurrence."""
    config, pinyin, sp = _state["config"], _state["pinyin"], _state["sp"]
    lexicon, allowed = _state["lexicon"], _state["reuse_classes"]
    eval_by_len = _state["reuse_eval_by_len"]
    slot = config["slot"]
    partner_share = float(slot.get("partner_share", 0.5))

    if _has_heldout(text, eval_by_len):
        stats["slot_reuse_skip_heldout"] += 1
        return
    found = zh_slot.find_slots(text, pinyin.table, lexicon.common_nouns, stats)
    for item in found:
        if item.cls in allowed:
            stats[f"slot_found_{item.cls}"] += 1
    candidates = [c for c in zh_slot.groups(text, found, stats) if c[1] in allowed]
    if not candidates:
        stats["slot_paragraphs_without_slot"] += 1
        return

    new_partners = _extract_partner_sentences(text, candidates, pinyin.table, eval_by_len) if is_train else ()
    try:
        multi = [c for c in candidates if len(c[2]) >= 2]
        if multi:
            source = "in_paragraph"
            orig_word, cls, spans = rng.choice(multi)
        elif rng.random() >= partner_share:
            stats["slot_reuse_skip_partner_share"] += 1
            return
        else:
            source = "partner"
            orig_word, cls, spans = rng.choice(candidates)

        got = None
        for _ in range(10):
            draw = lexicon.draw(rng, cls, avoid={orig_word})
            if draw is None:
                break
            cand = draw[0]
            if cand not in text and orig_word not in cand and not _has_heldout(cand, eval_by_len):
                got = draw
                break
        if got is None:
            stats[f"slot_reuse_skip_no_draw_{cls}"] += 1
            return
        new_word, syllables, tier = got
        new_text, target_forced, target_occs = _replace_spans(text, spans, new_word, syllables)

        if source == "partner":
            buf = partner_buf.get(cls)
            if not buf:
                stats["slot_reuse_skip_no_partner"] += 1
                return
            buf_list = list(buf)
            picked = None
            for _ in range(16):
                p_sent, p_orig, p_spans = buf_list[rng.randrange(len(buf_list))]
                if p_sent[:-1] not in text and new_word not in p_sent and p_orig not in new_word:
                    picked = (p_sent, p_orig, p_spans)
                    break
            if picked is None:
                stats["slot_reuse_skip_no_partner"] += 1
                return
            p_sent, p_orig, p_spans = picked
            p_new, p_forced, p_occs = _replace_spans(p_sent, p_spans, new_word, syllables)
            p_len = len(p_new)
            work_text = p_new + new_text
            forced = p_forced + [(a + p_len, b + p_len, r) for a, b, r in target_forced]
            first_occ = p_occs[0]
            later_occs = [(a + p_len, b + p_len) for a, b in target_occs]
        else:
            work_text = new_text
            forced = target_forced
            first_occ = target_occs[0]
            later_occs = target_occs[1:]

        if _has_heldout(work_text, eval_by_len):
            stats["slot_reuse_skip_heldout"] += 1
            return

        if plain:
            body_ids = sp.encode(work_text)
            if any(i in CONTROL for i in body_ids) or sp.decode(body_ids) != work_text:
                stats["slot_reuse_plain_skip"] += 1
                return
            if source == "partner" or len(body_ids) <= 126:
                win_start = 0
            else:
                lo, hi, t0 = 0, len(body_ids), 0
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if len(sp.decode(body_ids[:mid])) <= first_occ[0]:
                        t0 = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                win_start = max(0, t0 - rng.randint(0, min(16, t0)))
            at_end = (len(body_ids) - win_start) <= 126
            win_body = body_ids[win_start:] if at_end else body_ids[win_start:win_start + 127]
            window = [2] + win_body + ([3] if at_end else [])
            if len(window) < config["plain_minimum_tokens"] or len(window) > 128:
                stats["slot_reuse_plain_skip"] += 1
                return
            win_text = sp.decode(win_body)
            pos1 = win_text.find(new_word)
            if pos1 < 0 or win_text.find(new_word, pos1 + len(new_word)) < 0:
                stats["slot_reuse_plain_skip"] += 1
                return
            first_end = pos1 + len(new_word)
            split_m = None
            for m in range(1, len(win_body)):
                pref = sp.decode(win_body[:m])
                if len(pref) >= first_end and new_word in pref:
                    if new_word in sp.decode(win_body[m:]):
                        split_m = m
                    break
            if split_m is None:
                stats["slot_reuse_plain_skip"] += 1
                return
            part.add("plain", window, 1 + split_m)
            stats["plain_tokens"] += len(window)
            stats["slot_plain_replaced_paragraphs"] += 1
            stats[f"slot_replaced_{cls}_{tier}"] += 1
            stats[f"slot_reuse_source_{source}"] += 1
            stats[f"slot_reuse_plain_{source}"] += 1
            stats[f"slot_reuse_class_{cls}"] += 1
            return

        weights = config["sample"]["kind_weights"]
        kind = rng.choices(SLOT_KINDS, weights=[weights[k] for k in SLOT_KINDS])[0]
        accepted = None
        saw_encode = False
        for _ in range(REUSE_REDRAWS + 1):
            req = rng.choice(later_occs)
            sample = pinyin.sample(rng, work_text, kind, req, forced)
            if sample is None:
                continue
            context, keys, output, info = sample
            if new_word not in output:
                continue
            encoded = encode(sp, context, keys, output)
            if encoded is None:
                continue
            saw_encode = True
            ids, first, removed = encoded
            trimmed_ctx = context[removed:]
            if not trimmed_ctx or new_word not in trimmed_ctx:
                continue
            target_start = work_text.find(output, max(0, req[1] - len(output)), min(len(work_text), req[0] + len(output)))
            if target_start < 0:
                continue
            ctx_char_start = target_start - len(context) + removed
            if ctx_char_start > first_occ[0] or first_occ[1] > target_start:
                continue
            r_pos = ids.index(5)
            if new_word not in sp.decode(ids[2:r_pos]):
                continue
            accepted = (ids, first, removed, context, output)
            break

        if accepted is None:
            stats["slot_reuse_skip_no_context" if saw_encode else f"skip_{kind}"] += 1
            return

        ids, first, removed, context, output = accepted
        part.add(kind, ids, first)
        stats[f"slot_{kind}_replaced"] += 1
        prefix = f"{kind}_"
        stats[prefix + "tokens"] += len(ids)
        stats[prefix + "output_chars"] += len(output)
        ctx_tokens = ids.index(5) - 2
        stats[prefix + "context_tokens"] += ctx_tokens
        stats[prefix + "empty_context"] += ctx_tokens == 0
        stats[prefix + "context_trimmed"] += removed > 0
        stats[f"slot_replaced_{cls}_{tier}"] += 1
        stats["slot_context_reuse"] += 1
        stats[f"slot_reuse_source_{source}"] += 1
        stats[f"slot_reuse_pinyin_{source}"] += 1
        stats[f"slot_reuse_class_{cls}"] += 1
        stats["slot_reuse_pinyin_samples"] += 1
        stats["slot_reuse_context_chars_sum"] += len(context) - removed
        stats["slot_reuse_context_tokens_sum"] += ctx_tokens
    finally:
        for p_cls, item in new_partners:
            partner_buf[p_cls].append(item)


def _chunk_syllables(table, chunk_text, forced_by_word):
    """Reading syllables of all Han runs in chunk_text separated by '' boundaries, or None on untypeable."""
    runs_syls = []
    sorted_forced = sorted(forced_by_word.items(), key=lambda kv: -len(kv[0]))
    for m in HAN_RUN.finditer(chunk_text):
        run = m.group()
        inside, occupied = [], set()
        for word, syls in sorted_forced:
            start = 0
            while True:
                idx = run.find(word, start)
                if idx < 0:
                    break
                span = set(range(idx, idx + len(word)))
                if not (span & occupied):
                    occupied |= span
                    inside.append((idx, idx + len(word), syls))
                start = idx + len(word)
        inside.sort()
        segs = table.segment(run, inside) if inside else table.segment(run)
        if segs is not None:
            if runs_syls:
                runs_syls.append("")
            runs_syls.extend(s for _, _, r in segs for s in r)
    return runs_syls


def _lexicon(part, stats, rng, text, plain):
    """One lexicon-prompted paragraph: slot_hit (replaced), real_hit (natural slot), or noise_only."""
    config, pinyin, sp = _state["config"], _state["pinyin"], _state["sp"]
    lexicon, distractors = _state["lexicon"], _state["distractors"]
    lex = config["lexicon"]
    text = zh_lexicon.clean_text(text)
    found = zh_slot.find_slots(text, pinyin.table, lexicon.common_nouns, stats)
    candidates = zh_slot.groups(text, found, stats)
    if not candidates:
        stats["lex_paragraphs_without_slot"] += 1
        return
    real_candidates = [c for c in candidates if not distractors.is_heldout(c[0])]
    subs = ("slot_hit", "real_hit", "noise_only")
    sub = rng.choices(subs, weights=[lex["slot_hit_share"], lex["real_hit_share"], lex["noise_only_share"]])[0]
    max_words, solo_prob = lex["max_words"], lex["solo_probability"]

    if plain:
        forced_by_word, replaced_words, pos_words = {}, [], []
        work_text = text
        if sub == "slot_hit":
            rep = zh_slot.replace(rng, text, candidates, lexicon, lex["max_slots"])
            if rep is None or any(distractors.is_heldout(w) for _, _, _, w in rep[3]):
                sub = "real_hit" if real_candidates else "noise_only"
            else:
                work_text, forced, _, replaced_words = rep
                for a, b, syls in forced:
                    forced_by_word[work_text[a:b]] = syls
                pos_words = [w for _, _, _, w in replaced_words if not distractors.is_heldout(w)]
        if sub == "real_hit":
            if not real_candidates:
                sub = "noise_only"
            else:
                chosen = rng.sample(real_candidates, rng.randint(1, min(2, len(real_candidates))))
                pos_words = [c[0] for c in chosen]

        body_ids = sp.encode(work_text)
        total = len(body_ids)
        for start in range(0, total, 100):
            chunk = body_ids[start:start + 100]
            if start + 100 >= total:
                chunk = chunk + [3]
            if len(chunk) < config["plain_minimum_tokens"] or any(i in zh_lexicon.CONTROL for i in chunk):
                stats["plain_short_windows"] += 1
                continue
            chunk_text = sp.decode([i for i in chunk if i != 3])
            pos_in_chunk = [w for w in dict.fromkeys(pos_words) if w in chunk_text]
            if sub != "noise_only" and not pos_in_chunk:
                stats["lex_plain_skip_no_pos"] += 1
                continue
            syls = _chunk_syllables(pinyin.table, chunk_text, forced_by_word)
            if not syls:
                stats["lex_plain_skip_no_syls"] += 1
                continue
            if pos_in_chunk:
                k_dist = 0 if rng.random() < solo_prob else rng.randint(1, max(1, max_words - len(pos_in_chunk)))
            else:
                k_dist = rng.randint(1, max_words)
            dist = distractors.draw_for_syllables(
                rng, syls, rng.random() < 0.35, chunk_text, set(pos_in_chunk), k_dist
            )
            if sub == "noise_only" and not dist:
                stats["lex_plain_skip_no_distractor"] += 1
                continue
            lex_words = pos_in_chunk + dist
            rng.shuffle(lex_words)
            budget = 128 - len(chunk)
            hdr, hdr_toks, _ = zh_lexicon.prompt_context(sp, lex_words, "", budget)
            if not hdr_toks:
                stats["lex_plain_skip_encode"] += 1
                continue
            hdr_ids = sp.encode(hdr)
            window = [2] + hdr_ids + chunk
            part.add("plain", window, 1 + len(hdr_ids))
            stats[f"lex_plain_{sub}"] += 1
            stats["plain_tokens"] += len(window)
            stats["lex_plain_header_tokens"] += len(hdr_ids)
            stats["lex_plain_prompt_words"] += len(lex_words)
            if len(dist) == 0 and pos_in_chunk:
                stats["lex_plain_solo"] += 1
            if sub == "slot_hit":
                for cls, tier, _, w in replaced_words:
                    if w in pos_in_chunk:
                        stats[f"lex_replaced_{cls}_{tier}"] += 1
        return

    weights = config["sample"]["kind_weights"]
    kind = rng.choices(SLOT_KINDS, weights=[weights[k] for k in SLOT_KINDS])[0]
    forced, replaced_words, pos_words = (), [], []
    if sub == "slot_hit":
        rep = zh_slot.replace(rng, text, candidates, lexicon, lex["max_slots"])
        if rep is None or any(distractors.is_heldout(w) for _, _, _, w in rep[3]):
            sub = "real_hit" if real_candidates else "noise_only"
        else:
            new_text, forced, occurrences, replaced_words = rep
            span_start, span_end, _ = rng.choice(occurrences)
            sample = pinyin.sample(rng, new_text, kind, (span_start, span_end), forced)
            if sample is None:
                stats[f"skip_{kind}"] += 1
                return
            context, keys, output, info = sample
            pos_words = list(dict.fromkeys(w for _, _, _, w in replaced_words if w in output and not distractors.is_heldout(w)))
    if sub == "real_hit":
        if not real_candidates:
            sub = "noise_only"
        else:
            all_occ = [(a, b, w) for w, _, spans in real_candidates for a, b in spans]
            span_start, span_end, picked_word = rng.choice(all_occ)
            sample = pinyin.sample(rng, text, kind, (span_start, span_end))
            if sample is None:
                stats[f"skip_{kind}"] += 1
                return
            context, keys, output, info = sample
            pos_words = list(dict.fromkeys([picked_word] + [w for w, _, _ in real_candidates if w != picked_word and w in output]))[:2]
    if sub == "noise_only":
        sample = pinyin.sample(rng, text, kind)
        if sample is None:
            stats[f"skip_{kind}"] += 1
            return
        context, keys, output, info = sample

    if sub != "noise_only" and not pos_words:
        stats[f"lex_skip_no_pos_{kind}"] += 1
        return
    if pos_words:
        k_dist = 0 if rng.random() < solo_prob else rng.randint(1, max(1, max_words - len(pos_words)))
    else:
        k_dist = rng.randint(1, max_words)
    dist = distractors.draw_for_units(
        rng, info["units"], kind == "full", output, set(pos_words), k_dist
    )
    if sub == "noise_only" and not dist:
        stats[f"lex_skip_no_distractor_{kind}"] += 1
        return
    lex_words = pos_words + dist
    rng.shuffle(lex_words)
    r_ids, out_ids = sp.encode(keys), sp.encode(output)
    if sp.decode(out_ids) != output or sp.decode(r_ids) != keys or any(i in zh_lexicon.CONTROL for i in r_ids + out_ids):
        stats[f"skip_encode_{kind}"] += 1
        return
    budget = 129 - (len(r_ids) + len(out_ids) + 5)
    if budget <= 0:
        stats[f"skip_encode_{kind}"] += 1
        return
    full_ctx, hdr_toks, removed = zh_lexicon.prompt_context(sp, lex_words, context, budget)
    if not hdr_toks:
        stats[f"skip_encode_{kind}"] += 1
        return
    ctx_ids = sp.encode(full_ctx)
    if any(i in zh_lexicon.CONTROL for i in ctx_ids):
        stats[f"skip_encode_{kind}"] += 1
        return
    ids = [2, 4] + ctx_ids + [5] + r_ids + [6] + out_ids + [3]
    first = 4 + len(ctx_ids) + len(r_ids)
    part.add(kind, ids, first)
    stats[f"lex_{kind}_{sub}"] += 1
    prefix = f"{kind}_"
    stats[prefix + "tokens"] += len(ids)
    stats[prefix + "output_chars"] += len(output)
    stats[prefix + "context_tokens"] += len(ctx_ids)
    stats[prefix + "empty_context"] += len(ctx_ids) == hdr_toks
    stats[prefix + "context_trimmed"] += removed > 0
    stats[prefix + "header_tokens"] += hdr_toks
    stats[prefix + "prompt_words"] += len(lex_words)
    if len(dist) == 0 and pos_words:
        stats[f"lex_{kind}_solo"] += 1
    if sub == "slot_hit":
        for cls, tier, _, w in replaced_words:
            if w in pos_words:
                stats[f"lex_replaced_{cls}_{tier}"] += 1
                if w in output and w in context[removed:]:
                    stats["lex_context_reuse"] += 1


def _selected(job, stats):
    """(key, u, plain_cut, paragraphs, script, repeats) for each selected document of job, in file order
    (documents at or past the pinyin cut, outside P1 or in the memorization probe are left out)."""
    import pyarrow.parquet as pq
    config, pools = _state["config"], _state["pools"]
    split, source = job["split"], source_of(job["path"])
    label = config["label"]
    if split == "train":
        plain_fraction = config["chat_plain_fraction" if source == "chat" else "web_plain_fraction"]
        pinyin_fraction = config["chat_pinyin_fraction" if source == "chat" else "web_pinyin_fraction"]
    else:
        plain_fraction = config["validation_chat_plain_fraction" if source == "chat" else "validation_plain_fraction"]
        pinyin_fraction = config["validation_chat_pinyin_fraction" if source == "chat" else "validation_pinyin_fraction"]
    repeats = config.get("chat_pinyin_repeats", 1) if split == "train" and source == "chat" else 1
    plain_cut = int(plain_fraction * 2 ** 64)
    pinyin_cut = int((plain_fraction + pinyin_fraction) * 2 ** 64)
    if pools:
        thresholds, memo_threshold = pools["thresholds"], pools["memo_threshold"]
        pool_label, memo_label = pools["labels"]["pool"], pools["labels"]["memo"]
    handle = pq.ParquetFile(job["path"])
    columns = ["text", "dialogue", "turn", "script"] if source == "chat" else ["id", "text", "script"]
    for group in range(*job["groups"]):
        table = handle.read_row_group(group, columns=columns).to_pydict()
        if source == "chat":
            keys = [f"lccc/{d}/{t}" for d, t in zip(table["dialogue"], table["turn"])]
        else:
            keys = table["id"]
        for key, text, script in zip(keys, table["text"], table["script"]):
            stats["documents_seen"] += 1
            if pools and split == "train" and source != "chat":
                h = doc_hash(pool_label, key)
                if h >= thresholds["p1"]:
                    continue
                if h < thresholds["p20"] and doc_hash(memo_label, key) < memo_threshold:
                    stats["probe_excluded"] += 1
                    continue
            u = doc_hash(label, key)
            if u >= pinyin_cut:
                continue
            if source == "chat":
                text = text.strip()
                if not text or META_SPACE in text:
                    continue
                paragraphs = [text]
            else:
                paragraphs, _ = clean_paragraphs(text)
            yield key, u, plain_cut, paragraphs, script, repeats


def _slot_selected(job, stats, key_name="slot"):
    """_selected() narrowed for slot/lexicon mode and slot counting: simplified documents only, and of those a
    document_share by doc_hash(label/slot, id)."""
    config = _state["config"]
    share_cut = int(config[key_name].get("document_share", 1.0) * 2 ** 64)
    for key, u, plain_cut, paragraphs, script, repeats in _selected(job, stats):
        if script != "hans":
            stats["slot_skipped_hant_documents"] += 1
            continue
        if doc_hash(config["label"] + "/slot", key) >= share_cut:
            continue
        yield key, u, plain_cut, paragraphs


def run_job(job):
    config, sp = _state["config"], _state["sp"]
    label, mode = config["label"], config.get("mode")
    source = source_of(job["path"])
    part, stats = Part(stores_of(config)), Counter()
    if mode in ("slot", "lexicon"):
        tag = "slot" if mode == "slot" else "lex"
        reuse = _reuse_mode(config)
        partner_buf = (
            {c: deque(_state["reuse_seed_partners"].get(c, ()), maxlen=PARTNER_BUFFER) for c in _state["reuse_classes"]}
            if reuse else None
        )
        is_train = (job["split"] == "train")
        for key, u, plain_cut, paragraphs in _slot_selected(job, stats, mode):
            plain = u < plain_cut
            stats[f"{tag}_plain_documents" if plain else f"{tag}_pinyin_documents"] += 1
            rng = random.Random(doc_hash(label + "/rng", f"{key}#{tag}"))
            for paragraph in paragraphs:
                if reuse:
                    _slot_reuse(part, stats, rng, paragraph, plain, partner_buf, is_train)
                elif mode == "slot":
                    _slot(part, stats, rng, paragraph, plain)
                else:
                    _lexicon(part, stats, rng, paragraph, plain)
        part.save(Path(config["parts_dir"]) / job["name"])
        return job["name"], source, {s: len(part.lengths[s]) for s in part.stores}, dict(stats)
    for key, u, plain_cut, paragraphs, script, repeats in _selected(job, stats):
        if mode == "typo":
            if u < plain_cut:
                continue
            if script != "hans":
                stats["pinyin_skipped_hant_documents"] += 1
                continue
            stats["pinyin_documents"] += 1
            rng = random.Random(doc_hash(label + "/rng", f"{key}#typo"))
            for paragraph in paragraphs:
                stats["pinyin_paragraphs"] += 1
                _typo(part, stats, rng, paragraph)
            continue
        rng = random.Random(doc_hash(label + "/rng", key))
        if u < plain_cut:
            stats["plain_documents"] += 1
            for paragraph in paragraphs:
                _plain(part, stats, sp, paragraph, config["plain_minimum_tokens"])
        elif script == "hans":
            stats["pinyin_documents"] += 1
            for paragraph in paragraphs:
                stats["pinyin_paragraphs"] += 1
                _pinyin(part, stats, rng, paragraph)
            # chat_pinyin_repeats > 1 draws extra samples per train utterance, each from its own seed
            for r in range(1, repeats):
                extra = random.Random(doc_hash(label + "/rng", f"{key}#{r}"))
                for paragraph in paragraphs:
                    stats["pinyin_repeat_paragraphs"] += 1
                    _pinyin(part, stats, extra, paragraph)
        else:
            stats["pinyin_skipped_hant_documents"] += 1
    part.save(Path(config["parts_dir"]) / job["name"])
    counts = {s: len(part.lengths[s]) for s in part.stores}
    return job["name"], source, counts, dict(stats)


def count_job(job):
    """Slot-word counts {(class, word): n} over the documents slot mode reads (classes of zh_slot.FLAGS,
    n words as "N"), with no alignment check: the counts feed zh_slot.build_lexicon."""
    stats, counts = Counter(), Counter()
    for _, _, _, paragraphs in _slot_selected(job, stats):
        stats["slot_documents"] += 1
        for paragraph in paragraphs:
            stats["slot_paragraphs"] += 1
            for start, end, word, flag in zh_slot.posseg(paragraph):
                cls = zh_slot.FLAGS.get(flag)
                if cls and zh_slot.MIN_LENGTH <= end - start <= zh_slot.MAX_LENGTH and zh_slot.HAN.fullmatch(word):
                    counts[cls, word] += 1
    return job["name"], dict(stats), counts


def merge(parts_dir, names, output_dir, split, stores=STORES):
    result = {}
    for store in stores:
        directory = Path(output_dir) / store
        directory.mkdir(parents=True, exist_ok=True)
        lengths = [np.fromfile(Path(parts_dir) / n / f"{store}.lengths.bin", dtype="u1") for n in names]
        lengths = np.concatenate(lengths).astype("<u8") if lengths else np.zeros(0, "<u8")
        offsets = np.zeros(len(lengths) + 1, dtype="<u8")
        np.cumsum(lengths, out=offsets[1:])
        with open(directory / f"{split}.tokens.bin", "wb") as out:
            for n in names:
                out.write((Path(parts_dir) / n / f"{store}.tokens.bin").read_bytes())
        with open(directory / f"{split}.first.bin", "wb") as out:
            for n in names:
                out.write((Path(parts_dir) / n / f"{store}.first.bin").read_bytes())
        offsets.tofile(directory / f"{split}.offsets.bin")
        if (directory / f"{split}.tokens.bin").stat().st_size != 2 * int(offsets[-1]):
            raise ValueError(f"{store}/{split} token size mismatch")
        result[store] = {"examples": int(len(lengths)), "tokens": int(offsets[-1]),
                         "files": {f"{split}.{k}.bin": sha256(directory / f"{split}.{k}.bin")
                                   for k in ("tokens", "offsets", "first")}}
    return result


def preview(output_dir, sp, count=40, stores=STORES):
    lines = []
    for store in stores:
        directory = Path(output_dir) / store
        ids = np.fromfile(directory / "validation.tokens.bin", dtype="<u2")
        offsets = np.fromfile(directory / "validation.offsets.bin", dtype="<u8")
        first = np.fromfile(directory / "validation.first.bin", dtype="u1")
        for i in range(min(count, len(first))):
            seq = ids[offsets[i]:offsets[i + 1]].tolist()
            if store == "plain":
                lines.append({"store": store, "text": sp.decode(seq)})
                continue
            r, o = seq.index(5), seq.index(6)
            lines.append({"store": store, "context": sp.decode(seq[2:r]), "keys": sp.decode(seq[r + 1:o]),
                          "output": sp.decode(seq[int(first[i]):-1])})
    with open(Path(output_dir) / "preview.jsonl", "w", encoding="utf-8", newline="\n") as out:
        for line in lines:
            out.write(json.dumps(line, ensure_ascii=False) + "\n")


def build(config, export, output_dir, identity, max_groups=0):
    import sentencepiece as spm
    started = time.time()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; remove it first")
    if sha256(config["tokenizer"]) != config["tokenizer_sha256"]:
        raise ValueError("tokenizer identity mismatch")
    if config.get("pools_path"):
        pools = json.loads(Path(config["pools_path"]).read_text("utf-8"))
        if pools["status"] != "complete" or (identity.get("frozen") and
                                              pools["export"]["manifest_sha256"] != identity["manifest_sha256"]):
            raise ValueError("pools.json does not match the export")
    if sha256(config["readings"]) != config["readings_sha256"]:
        raise ValueError("reading table identity mismatch")
    slot = config.get("mode") in ("slot", "lexicon")
    if config.get("mode") == "slot" and sha256(config["slot"]["lexicon"]) != config["slot"]["lexicon_sha256"]:
        raise ValueError("slot lexicon identity mismatch")
    if config.get("mode") == "lexicon" and sha256(config["lexicon"]["lexicon"]) != config["lexicon"]["lexicon_sha256"]:
        raise ValueError("lexicon identity mismatch")
    config = dict(config, parts_dir=str(output_dir / "parts"),
                  **({"_export_dir": str(export)} if _reuse_mode(config) else {}))
    manifest = {"format": FORMAT, "status": "partial", "stores": {}, "stats": {}}
    with ProcessPoolExecutor(config["workers"], initializer=_init, initargs=(config,)) as pool:
        for split in SPLITS:
            todo = jobs(export, split, config["row_groups_per_job"], max_groups)
            names, stats, sources = [], Counter(), {}
            for done, (name, source, counts, part_stats) in enumerate(pool.map(run_job, todo), 1):
                names.append(name)
                stats.update(part_stats)
                for store, n in counts.items():
                    sources.setdefault(store, Counter())[source] += n
                if done % 20 == 0 or done == len(todo):
                    print(f"{split} {done}/{len(todo)} jobs {time.time() - started:.0f}s", flush=True)
            manifest["stores"][split] = merge(config["parts_dir"], names, output_dir, split, stores_of(config))
            for store in stores_of(config):
                manifest["stores"][split][store]["sources"] = dict(sources.get(store, {}))
            if _reuse_mode(config) and stats.get("slot_reuse_pinyin_samples", 0):
                n_reuse = stats["slot_reuse_pinyin_samples"]
                stats["slot_reuse_mean_context_chars"] = round(stats["slot_reuse_context_chars_sum"] / n_reuse, 2)
                stats["slot_reuse_mean_context_tokens"] = round(stats["slot_reuse_context_tokens_sum"] / n_reuse, 2)
            manifest["stats"][split] = dict(sorted(stats.items()))
    shutil.rmtree(config["parts_dir"])
    sp = spm.SentencePieceProcessor(model_file=config["tokenizer"])
    preview(output_dir, sp, stores=stores_of(config))
    here = Path(__file__).resolve().parent
    manifest.update({
        "status": "complete",
        "export": identity,
        "pools_sha256": sha256(config["pools_path"]) if config.get("pools_path") else None,
        "tokenizer_sha256": config["tokenizer_sha256"],
        "config": {k: v for k, v in config.items() if k not in ("parts_dir", "_export_dir")},
        "max_row_groups": max_groups,
        "code_sha256": {name: sha256(here / name) for name in ("zh_pinyin.py", "zh_pinyin_data.py", "zh_typo.py")
                        + (("zh_slot.py", "zh_readings.py") if slot else ())
                        + (("zh_lexicon.py",) if config.get("mode") == "lexicon" else ())},
        "readings_sha256": config["readings_sha256"],
        "libraries": {"sentencepiece": importlib.metadata.version("sentencepiece"),
                      **({"jieba": zh_slot.jieba_version()} if slot else {})},
    })
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "run.json", {"seconds": round(time.time() - started, 1)})
    return manifest


def count(config, export, max_groups=0):
    """Merged count_job() over the train split: (Counter{(class, word): n}, stats)."""
    config = dict(config, mode="slot-count")
    counts, stats = Counter(), Counter()
    started = time.time()
    with ProcessPoolExecutor(config["workers"], initializer=_init, initargs=(config,)) as pool:
        todo = jobs(export, "train", config["row_groups_per_job"], max_groups)
        for done, (_, part_stats, part_counts) in enumerate(pool.map(count_job, todo), 1):
            counts.update(part_counts)
            stats.update(part_stats)
            if done % 20 == 0 or done == len(todo):
                print(f"count {done}/{len(todo)} jobs {time.time() - started:.0f}s", flush=True)
    return counts, dict(sorted(stats.items()))
