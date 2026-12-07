"""Local replica of Vime's Chinese candidate pipeline (plain full pinyin keyboard), for testing changes
without phones.

What it mirrors, from the Vime sources (Shared/Chinese):
- Rime: Vime's patched librime and compiled RimeData, through rime_server.py (WSL), one snapshot per key.
- Per-key model ranking (ChineseInputSession rounds + ChineseCandidateRanking): slots, sentence and
  place penalties, continuity bonus (`kept`) from the previous key's shown first sentence, and the
  stitched reading (settled text + lookup of the rest) with keepBonus - stitchCost.
- Model scoring (ChinesePrefixScoring, sharedStart): log P of [BOS] + encode(context + candidate)
  from where the candidates part from the context; the whole call fails on any ineligible candidate.
- Pause generation (ChineseSentenceGeneration.generateAndWeigh, v2 task mode): constrained beam search
  (beam 16, 10 results) over tokens of dictionary characters, then
  * keys that read as full syllables: gen + 1.6 x lm ranking, decided on the lm margin over the lead
    (leadMargin 3.0, showMargin 0, secondaryMargin -3.5, at most 2 shown);
  * other keys (abbreviated): the unified pool of the generated sentences and the lead, each weighed
    by task + 1.6 x lm + tokenBonus x tokens (Tuning: leadMargin -inf, secondaryMargin -2.0); a
    protected lead (word, user phrase) or one that does not spell the keys is never displaced.
- Placement (ChineseCandidateList.slots): a leading generated sentence goes first, else from rank 2.

- Corrections at the pause: word corrections (PinyinSpellingCorrection, up to two dictionary words one
  edit away, never first) and the sentence correction (ChineseSentenceCorrection: edits near the two
  weakest tokens, looked up in Rime, scored against the shown sentence; leads past leadMargin 5.5).
  `--race` picks which of correction and generation lands first when both would lead; the default,
  generation first, is the order that matches phone eval runs.

Not modelled: timing windows (every model call is taken to come in time; the phone halves the
weighed sentences after a missed window), mixed-word splits, emoji,
learning and the personal ranking cache (a fresh profile), traditional script, nine-key, shuangpin.

The model runs in PyTorch FP32 from the checkpoint (the phone runs Core ML INT8 of the same weights).

    python -X utf8 scripts/zh/vime_sim/vime_sim.py --records RECORDS.jsonl --tokenizer VimeChineseTokenizerV1.model \
        --out outputs/vime_sim/RUN [--checkpoint artifacts/models/tiny-zh13-12k-pinyin-colloq-c40/final.pt]
        [--kinds full,first] [--limit N] [--tuning tokenBonus=0.5,...]

RECORDS: one JSON object per line with `id`, `text` (the sentence meant), `full_input`, optional
`abbreviations` [{input}] and optional `context`. --kinds: `full`, `first` (the first abbreviation),
`abbr<K>` (abbreviation K; the phone ab-full preset types full + abbr2), `all` (every abbreviation). The per-case file holds the candidate texts: keep --out out of git when
the records are private.
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rime_client import RimeClient  # noqa: E402
from vimeml.deployment import zh_search  # noqa: E402
from vimeml.deployment.zh_torch_backend import ModelBatchBackend  # noqa: E402

BOS, EOS = 2, 3
RESERVED = {4, 5, 6}             # ChineseLanguageModel.reservedTokens
MARKERS = set(range(2, 7))       # bos ... outputMarker
CONTEXT_LENGTH = 128
DEFAULT_CHECKPOINT = ROOT / "artifacts/models/tiny-zh13-12k-pinyin-colloq-c40/final.pt"


# ChineseCandidateRanking
CANDIDATE_LIMIT, PLACE_PENALTY, SENTENCE_LIMIT = 8, 1.0, 16
SENTENCE_PLACE_PENALTY, SHOWN_SENTENCES, KEEP_BONUS, STITCH_COST = 0.1, 3, 2.0, 1.0
# ChineseSentenceGeneration statics (the full-syllable path)
LETTERS = range(4, 49)
LEAD_MARGIN, SHOW_MARGIN, MAX_SHOWN, SECONDARY_MARGIN = 3.0, 0.0, 2, -3.5
EDIT_COST = 8


@dataclass
class Tuning:
    """ChineseSentenceGeneration.Tuning (names as in Swift)."""
    rescoreWeight: float = 1.6
    unified: bool = True
    unifiedFullSyllables: bool = False
    rimePool: int = 0
    tokenBonus: float = 0.0
    leadMargin: float = -math.inf
    toleranceGuard: bool = True
    secondaryMargin: float = -2.0
    generation: bool = True       # simulator switch: pause generation on/off
    ranking: bool = True          # simulator switch: per-key model ranking on/off
    lexiconBonus: float = 0.0     # experiment: + this x lexicon-covered characters on lm (see LEXICON)

    def update(self, spec):
        for item in filter(None, (spec or "").split(",")):
            name, value = item.split("=", 1)
            kind = type(getattr(self, name))
            setattr(self, name, value.lower() in ("1", "true", "yes") if kind is bool else kind(float(value))
                    if kind is int else kind(value))
        return self


def is_ideographic(ch):
    o = ord(ch)
    return (0x3006 <= o <= 0x3007 or 0x3021 <= o <= 0x3029 or 0x3038 <= o <= 0x303A or 0x3400 <= o <= 0x4DBF
            or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x3FFFF)


def has_ideograph(text):
    return any(map(is_ideographic, text))


def sentence_context(text, limit=64):
    """VimeLanguageModel.sentenceContext."""
    tail = text[-limit:]
    ends = [i for i, ch in enumerate(tail) if ch in "\n\r  。．！？!?"]
    if ends:
        tail = tail[ends[-1] + 1:]
    return tail.lstrip()


# ---------------------------------------------------------------- pinyin

SYLLABLES = set("""
a ai an ang ao ba bai ban bang bao bei ben beng bi bian biang biao bie bin bing bo bu ca cai can
cang cao ce cei cen ceng cha chai chan chang chao che chen cheng chi chong chou chu chua chuai chuan
chuang chui chun chuo ci cong cou cu cuan cui cun cuo da dai dan dang dao de dei den deng di dia
dian diao die ding diu dong dou du duan dui dun duo e ei en eng er fa fan fang fei fen feng fiao fo
fou fu ga gai gan gang gao ge gei gen geng gong gou gu gua guai guan guang gui gun guo ha hai han
hang hao he hei hen heng hong hou hu hua huai huan huang hui hun huo ji jia jian jiang jiao jie jin
jing jiong jiu ju juan jue jun ka kai kan kang kao ke kei ken keng kong kou ku kua kuai kuan kuang
kui kun kuo la lai lan lang lao le lei leng li lia lian liang liao lie lin ling liu lo long lou lu
luan lun luo lv lve ma mai man mang mao me mei men meng mi mian miao mie min ming miu mo mou mu na
nai nan nang nao ne nei nen neng ni nian niang niao nie nin ning niu nong nou nu nuan nun nuo nv nve
o ou pa pai pan pang pao pei pen peng pi pian piao pie pin ping po pou pu qi qia qian qiang qiao qie
qin qing qiong qiu qu quan que qun ran rang rao re ren reng ri rong rou ru rua ruan rui run ruo sa
sai san sang sao se sen seng sha shai shan shang shao she shei shen sheng shi shou shu shua shuai
shuan shuang shui shun shuo si song sou su suan sui sun suo ta tai tan tang tao te tei teng ti tian
tiao tie ting tong tou tu tuan tui tun tuo wa wai wan wang wei wen weng wo wu xi xia xian xiang xiao
xie xin xing xiong xiu xu xuan xue xun ya yan yang yao ye yi yin ying yo yong you yu yuan yue yun za
zai zan zang zao ze zei zen zeng zha zhai zhan zhang zhao zhe zhei zhen zheng zhi zhong zhou zhu
zhua zhuai zhuan zhuang zhui zhun zhuo zi zong zou zu zuan zui zun zuo""".split())


def is_full_syllables(text):
    """PinyinSpellingCorrection.isFullSyllables."""
    n = len(text)
    ok = [True] + [False] * n
    for end in range(1, n + 1):
        ok[end] = any(ok[s] and text[s:end] in SYLLABLES for s in range(max(0, end - 6), end))
    return ok[n]


def is_one_edit(a, b):
    """PinyinSpellingCorrection.isOneEdit."""
    if a == b:
        return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    long_, short = (a, b) if len(a) > len(b) else (b, a)
    if len(long_) != len(short) + 1:
        return False
    i = 0
    while i < len(short) and long_[i] == short[i]:
        i += 1
    return long_[i + 1:] == short[i:]


class Lexicon:
    """ChinesePinyinLexicon from Rime's compiled table (vime_rime_character_readings)."""

    def __init__(self, lines):
        readings = {}
        for line in lines.split("\n"):
            parts = line.split("\t")
            if len(parts) in (2, 3) and len(parts[0]) == 1:
                readings.setdefault(parts[0], set()).add(parts[1])
        self.spellings = {}
        for ch, syllables in readings.items():
            own = set()
            for s in syllables:
                if not s or not all("a" <= c <= "z" for c in s):
                    continue
                own.update((s, s[0]))
                if len(s) > 2 and s[:2] in ("zh", "ch", "sh"):
                    own.add(s[:2])
            self.spellings[ch] = sorted(own, key=lambda x: (-len(x), x))

    def letter_spans(self, text, keys):
        """PinyinSpellingCorrection.letterSpans: the letters of `keys` each character of `text` spells
        (initials allowed at cost 1, one slip per full syllable at `EDIT_COST`), or None."""
        n = len(keys)
        best = [[None] * (n + 1) for _ in range(len(text) + 1)]
        step = [[0] * (n + 1) for _ in range(len(text) + 1)]
        best[0][0] = 0
        for i, ch in enumerate(text):
            ways = []
            for sp in self.spellings.get(ch, ()):
                ways.append((sp, len(sp), 0))
                initial = 2 if len(sp) > 1 and sp[0] in "zcs" and sp[1] == "h" else 1
                if initial < len(sp):
                    ways.append((sp, initial, 1))
            for j in range(n + 1):
                before = best[i][j]
                if before is None:
                    continue

                def reach(length, cost):
                    if j + length <= n and (best[i + 1][j + length] is None or before + cost < best[i + 1][j + length]):
                        best[i + 1][j + length] = before + cost
                        step[i + 1][j + length] = length

                for sp, length, cost in ways:
                    target = sp[:length]
                    if j + length <= n and keys[j:j + length] == target:
                        reach(length, cost)
                    if cost:
                        continue
                    for typed in range(max(1, length - 1), length + 2):
                        if j + typed <= n and is_one_edit(keys[j:j + typed], target):
                            reach(typed, EDIT_COST)
        if best[len(text)][n] is None:
            return None
        spans, end = [], n
        for i in range(len(text), 0, -1):
            length = step[i][end]
            spans.append((end - length, end))
            end -= length
        return spans[::-1]


class VimeIndex(zh_search.Index):
    """zh_search.Index over Vime's vocabulary rule (ChineseConstrainedGeneration.Vocabulary): each
    token decoded on its own (ids < 8 never), every character ideographic and in the lexicon, at
    most 4096 spellings."""

    def __init__(self, sp, lexicon):
        self.char_spellings = {s for v in lexicon.spellings.values() for s in v}
        self.by_spelling, self.max_len, self.skipped = {}, 0, 0
        for tid in range(8, sp.get_piece_size()):
            piece = sp.decode([tid])
            if not piece or not all(is_ideographic(c) and c in lexicon.spellings for c in piece):
                continue
            options = [[(s, 0 if len(s) > 2 or s in SYLLABLES else 1) for s in lexicon.spellings[c]] for c in piece]
            if math.prod(len(o) for o in options) > zh_search.MAX_SPELLINGS:
                self.skipped += 1
                continue
            for parts in _product(options):
                s = "".join(p for p, _ in parts)
                k = sum(a for _, a in parts)
                slot = self.by_spelling.setdefault(s, {})
                slot[tid] = min(k, slot.get(tid, k))
                self.max_len = max(self.max_len, len(s))


def _product(options):
    from itertools import product
    return product(*options)


# ---------------------------------------------------------------- model

class Model:
    def __init__(self, checkpoint, tokenizer, device):
        import sentencepiece as spm
        from vimeml.training.model_zh13 import GPTZh13Config, TinyGPTZh13
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("architecture") != "tiny_gpt_zh13":
            raise SystemExit(f"{checkpoint}: expected a tiny_gpt_zh13 checkpoint")
        self.net = TinyGPTZh13(GPTZh13Config(**saved["model_config"]))
        self.net.load_state_dict(saved["model"], strict=True)
        self.net.to(device).float().eval()
        self.device = device
        self.sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
        self.backend = ModelBatchBackend(self.net, device)
        self.lps = {}
        self.ids = {}
        self.calls = 0

    def encode(self, text, banned=RESERVED):
        """Token ids when `text` encodes back to itself without banned ids, else None."""
        key = (text, tuple(sorted(banned)))
        if key not in self.ids:
            if not text:
                self.ids[key] = []
            else:
                ids = self.sp.encode(text)
                ok = self.sp.decode(ids).encode() == text.encode() and not any(i in banned for i in ids)
                self.ids[key] = ids if ok else None
        return self.ids[key]

    @torch.inference_mode()
    def fill(self, seqs):
        need = sorted({s for s in seqs if s not in self.lps}, key=len)
        start = 0
        while start < len(need):
            end = min(len(need), start + 64)
            group = need[start:end]
            width = max(map(len, group))
            x = torch.zeros((len(group), width), dtype=torch.long)
            for r, s in enumerate(group):
                x[r, :len(s)] = torch.tensor(s)
            out = self.net(x.to(self.device))
            logits = out[0] if isinstance(out, tuple) else out
            lp = logits.float().log_softmax(-1)
            nxt = x[:, 1:].to(self.device)
            picked = lp[:, :-1].gather(-1, nxt[..., None])[..., 0].cpu().numpy().astype(np.float64)
            for r, s in enumerate(group):
                self.lps[s] = picked[r, :len(s) - 1]
            self.calls += 1
            start = end

    def scores(self, context, candidates, shared_start=True):
        """ChinesePrefixScoring.scores (ChineseLanguageModel.scores: sharedStart): None when the call fails."""
        if not candidates or len(set(candidates)) != len(candidates) or not all(candidates):
            return None
        ctx = self.encode(context)
        if ctx is None:
            return None
        context_ids = [BOS] + ctx
        seqs = []
        for c in candidates:
            ids = self.encode(context + c)
            if ids is None:
                return None
            seqs.append(tuple([BOS] + ids))
        starts = []
        for s in seqs:
            common = 0
            while common < min(len(context_ids), len(s)) and context_ids[common] == s[common]:
                common += 1
            starts.append(common)
        if shared_start:
            starts = [min(starts)] * len(starts)
        if any(st < 1 or len(s) <= st or len(s) > CONTEXT_LENGTH for s, st in zip(seqs, starts)):
            return None
        self.fill(seqs)
        # lps[s][i] scores token i + 1
        return [float(self.lps[s][st - 1:].sum()) for s, st in zip(seqs, starts)]

    def token_scores(self, context, text):
        """ChineseLanguageModel.tokenScores: [(token text, log P)] of `text` after `context`, or None."""
        ctx, ids = self.encode(context), self.encode(context + text) if text else None
        if ctx is None or ids is None:
            return None
        context_ids, seq = [BOS] + ctx, tuple([BOS] + ids)
        common = 0
        while common < min(len(context_ids), len(seq)) and context_ids[common] == seq[common]:
            common += 1
        if common < 1 or len(seq) <= common or len(seq) > CONTEXT_LENGTH:
            return None
        self.fill([seq])
        return [(self.sp.decode([seq[k]]), float(self.lps[seq][k - 1])) for k in range(common, len(seq))]

    def task_scores(self, texts, prompt):
        """ChineseSentenceGeneration.taskScores: (score, token count) of each text and EOS after the
        task prompt, or None."""
        out, seqs = [], []
        for t in texts:
            ids = self.encode(t, MARKERS)
            if not ids or len(prompt) + len(ids) + 1 > CONTEXT_LENGTH:
                out.append(None)
                continue
            s = tuple(prompt + ids + [EOS])
            seqs.append(s)
            out.append((s, len(ids)))
        self.fill(seqs)
        return [None if o is None else (float(self.lps[o[0]][len(prompt) - 1:].sum()), o[1]) for o in out]


# ---------------------------------------------------------------- ranking

def sentence_run(cands):
    for i, c in enumerate(cands):
        if not c["sentence"]:
            return i
    return len(cands)


def rime_order(count, run):
    return ([0] if run else []) + list(range(run, max(count, run)))


def make_slots(cands, run):
    seen = set()

    def eligible(i):
        c = cands[i]
        ok = c["covers"] and not c["user"] and has_ideograph(c["genuine"]) and c["genuine"] not in seen
        if ok:
            seen.add(c["genuine"])
        return ok

    sentences = []
    if run and eligible(0):
        sentences = [0] + [i for i in range(1, run)][:SENTENCE_LIMIT - 1]
        sentences = [0] + [i for i in sentences[1:] if eligible(i)]
    shown = ([0] if run else []) + list(range(run, len(cands)))
    others = [i for i in shown[:CANDIDATE_LIMIT] if not i < run and eligible(i)]
    return sentences, others


def ranked(indices, score, penalty, bonus=None):
    bonus = bonus or {}
    value = [score[indices[p]] - penalty * p + KEEP_BONUS * bonus.get(indices[p], 0) for p in range(len(indices))]
    return [indices[p] for p in sorted(range(len(indices)), key=lambda p: (-value[p], p))]


def model_order(count, run, sentences, others, scores, kept):
    """ChineseCandidateRanking.order."""
    fallback = rime_order(count, run)
    alls = sentences + others
    if len(alls) != len(scores) or len(alls) <= 1 or not all(map(math.isfinite, scores)):
        return fallback
    score = dict(zip(alls, scores))
    order = fallback
    if len(sentences) > 1:
        best = ranked(sentences, score, SENTENCE_PLACE_PENALTY, kept)[:SHOWN_SENTENCES]
        order = best + list(range(run, max(count, run)))
    places = [p for p in range(len(order)) if (p == 0 and order[0] in sentences) or order[p] in others]
    if len(places) <= 1:
        return order
    for p, i in zip(places, ranked([order[p] for p in places], score, PLACE_PENALTY)):
        order[p] = i
    return order


def kept_by(settled, cands, run):
    if not settled:
        return {}
    out = {}
    for i in range(run):
        shared = 0
        for a, b in zip(cands[i]["genuine"], settled):
            if a != b:
                break
            shared += 1
        if shared:
            out[i] = shared / len(settled)
    return out


# ---------------------------------------------------------------- generation decisions

@dataclass
class Pooled:
    text: str
    task: float
    model: float
    tokens: int
    generated: bool = True

    def total(self, t):
        return self.task + t.rescoreWeight * self.model + t.tokenBonus * self.tokens


def decide_pool(pool, lead, protected, t):
    """ChineseSentenceGeneration.decide(pool:...): (shown texts, leads) or None."""
    lead_m = next((p for p in pool if p.text == lead), None)
    if lead_m is None:
        return None
    order = sorted(range(len(pool)), key=lambda i: (-pool[i].total(t), i))
    rank = [pool[i] for i in order]
    top = rank[0]
    if not math.isfinite(top.total(t)):
        return None
    leads, picked, seen = False, [], {lead}
    if top.text != lead:
        margin = top.total(t) - lead_m.total(t)
        if not protected and margin >= t.leadMargin:
            leads = True
        if leads or margin >= SHOW_MARGIN:
            picked.append(top.text)
            seen.add(top.text)
    reference = max(lead_m.total(t), top.total(t))
    for p in rank:
        if len(picked) >= MAX_SHOWN:
            break
        if p.text in seen:
            continue
        seen.add(p.text)
        if p.total(t) - reference >= t.secondaryMargin:
            picked.append(p.text)
    return (picked, leads) if picked else None


def decide_ranked(ranked_, lead, current, protected):
    """ChineseSentenceGeneration.decide(ranked:...): ranked_ = [(text, gen, lm, total)] best first."""
    if lead is None:
        seen, picked = set(), []
        for r in ranked_:
            if r[0] and r[0] not in seen:
                seen.add(r[0])
                picked.append(r[0])
        picked = picked[:MAX_SHOWN]
        return (picked, not protected) if picked else None
    if current is None or not math.isfinite(current):
        return None
    valid = [r for r in ranked_ if r[0] and r[2] is not None and math.isfinite(r[2])]
    if not valid:
        return None
    top = valid[0]
    leads, picked, seen = False, [], {lead}
    if top[0] != lead:
        margin = top[2] - current
        if not protected and margin >= LEAD_MARGIN:
            leads = True
            picked.append(top[0])
            seen.add(top[0])
        elif margin >= SHOW_MARGIN:
            picked.append(top[0])
            seen.add(top[0])
    reference = max(current, top[2])
    for r in valid:
        if len(picked) >= MAX_SHOWN:
            break
        if r[0] in seen:
            continue
        seen.add(r[0])
        if r[2] - reference >= SECONDARY_MARGIN:
            picked.append(r[0])
    return (picked, leads) if picked else None


RIME_POOL_MAX = 4   # Rime sentences recorded for the pool; Tuning.rimePool above this is clamped


LEXICON = set()     # experiment: words for Tuning.lexiconBonus (set by replay.py --lexicon)
LEXICON_LENGTHS = ()


def set_lexicon(words):
    global LEXICON, LEXICON_LENGTHS
    LEXICON = set(words)
    LEXICON_LENGTHS = sorted({len(w) for w in LEXICON}, reverse=True)


def lexicon_coverage(text):
    """Characters of `text` inside some occurrence of a LEXICON word."""
    covered = [False] * len(text)
    for n in LEXICON_LENGTHS:
        for i in range(len(text) - n + 1):
            if text[i:i + n] in LEXICON:
                covered[i:i + n] = [True] * n
    return sum(covered)


def decide_trace(p, t):
    """The pause decision from a collect_pause() trace: (shown, leads, path) or None."""
    if p is None or not p["gen"]:
        return None
    if t.lexiconBonus and LEXICON:
        def lift(text, s):
            return None if s is None else s + t.lexiconBonus * lexicon_coverage(text)
        p = dict(p, lm=None if p["lm"] is None else
                 [lift(g[0], s) for g, s in zip(p["gen"], p["lm"])] + p["lm"][len(p["gen"]):],
                 current=lift(p["lead"], p["current"]) if p["lead"] is not None else p["current"],
                 extras=[[x, task, n, k, lift(x, s)] for x, task, n, k, s in p["extras"]])
    lead, protected = p["lead"], p["protected"]
    if t.unified and lead is not None and (t.unifiedFullSyllables or not p["full"]):
        if p["lm"] is None:
            return None
        pool = [Pooled(g[0], g[1], s, g[2], True) for g, s in zip(p["gen"], p["lm"])]
        for x, task, n, k, s in p["extras"]:
            if k < min(t.rimePool, RIME_POOL_MAX) and s is not None:
                pool.append(Pooled(x, task, s, n, False))
        pool = [m for m in pool if math.isfinite(m.model) and math.isfinite(m.task)]
        d = decide_pool(pool, lead, protected or (t.toleranceGuard and p["tolerated"]), t)
        return None if d is None else (d[0], d[1], "unified")
    if p["lm"] is None:
        return None
    gen, lm = p["gen"], p["lm"]
    rows = [(g[0], g[1], lm[i], g[1] + t.rescoreWeight * lm[i]) for i, g in enumerate(gen)]
    rows = [rows[i] for i in sorted(range(len(rows)), key=lambda i: (-rows[i][3], i))]
    d = decide_ranked(rows, lead, p["current"], protected)
    return None if d is None else (d[0], d[1], "ranked")


def finish(trace, t, race="generation"):
    """Pause results raced and placed: the Outcome for one case."""
    out = Outcome(shown=([trace["stitched"]] if trace["stitched"] else []) + trace["rime_texts"],
                  lead_before=trace["lead_before"])
    decision = decide_trace(trace["pause"], t) if t.generation else None
    if decision is not None:
        out.generated, out.generated_leads, out.path = decision
    sentence = trace["sentence"]
    sentence_leads = bool(sentence and sentence[1])
    if race == "generation":
        sentence_leads = sentence_leads and not out.generated_leads
    else:
        out.generated_leads = out.generated_leads and not sentence_leads
    seen, corrections = set(), []
    for text in ([sentence[0]] if sentence else []) + trace["words"]:
        if text not in seen:
            seen.add(text)
            corrections.append(text)
    corrections = corrections[:SHOWN_CORRECTIONS]
    out.corrections, out.correction_leads = corrections, sentence_leads and sentence is not None
    if out.generated or corrections:
        out.shown = Simulator.place(trace["rime_texts"], trace["rime_lead"], out.generated, out.generated_leads,
                                    corrections, out.correction_leads, trace["stitched"])
    return out


# ---------------------------------------------------------------- corrections

WORD_LENGTHS, WORD_SYLLABLES, SHOWN_CORRECTIONS = range(4, 15), 4, 2
INSERTIONS = "aeiouhngr"
SENTENCE_INSERTIONS = "aeiouhngrbcdfjklmpqstvwxyz"
ABBREVIATIONS = set("b c ch d f g h j k l m n p q r s sh t w x y z zh".split())


@dataclass
class CorrectionTuning:
    """ChineseSentenceCorrection.Tuning."""
    swap: float = 0.5
    neighbour: float = 1.0
    drop: float = 2.0
    insert: float = 1.0
    leadMargin: float = 5.5
    showMargin: float = 2.5
    slack: int = 2
    perSpelling: int = 3
    spellingLimit: int = 128


def _neighbours():
    pos = {}
    for row, keys, inset in ((0, "qwertyuiop", 0.0), (1, "asdfghjkl", 0.5), (2, "zxcvbnm", 1.4)):
        for col, k in enumerate(keys):
            pos[k] = (col + inset, row)
    out = {}
    for k, (x0, y0) in pos.items():
        near = [(o, math.hypot(x - x0, y - y0)) for o, (x, y) in pos.items()]
        out[k] = [o for o, d in sorted((n for n in near if 0 < n[1] <= 1.25), key=lambda n: (n[1], n[0]))]
    return out


NEIGHBOURS = _neighbours()


def syllable_count(text):
    """PinyinSpellingCorrection.syllableCount."""
    n = len(text)
    fewest = [0] + [None] * n
    for end in range(1, n + 1):
        for start in range(max(0, end - 6), end):
            if fewest[start] is not None and text[start:end] in SYLLABLES:
                fewest[end] = min(fewest[end] if fewest[end] is not None else 1 << 30, fewest[start] + 1)
    return fewest[n]


def wants_word_correction(text, top):
    """PinyinSpellingCorrection.wantsCorrection."""
    if len(text) not in WORD_LENGTHS or not all("a" <= c <= "z" for c in text):
        return False
    count = syllable_count(text)
    if count is not None:
        if count > WORD_SYLLABLES:
            return False
        return True if top is None or not top["covers"] else top["sentence"]
    if top is None or not top["covers"]:
        return True
    return top["sentence"] or top["quality"] < 0.75


def word_spellings(text, limit=24):
    """PinyinSpellingCorrection.spellings(for:)."""
    letters, found, seen = list(text), [], {text}

    def add(cand):
        t = "".join(cand)
        if t in seen or not is_full_syllables(t):
            seen.add(t)
            return False
        seen.add(t)
        found.append(t)
        return len(found) >= limit

    for i in range(len(letters) - 1):
        if letters[i] != letters[i + 1]:
            c = letters[:]
            c[i], c[i + 1] = c[i + 1], c[i]
            if add(c):
                return found
    for i in range(len(letters)):
        for nb in NEIGHBOURS.get(letters[i], ()):
            c = letters[:]
            c[i] = nb
            if add(c):
                return found
    for i in range(len(letters)):
        if add(letters[:i] + letters[i + 1:]):
            return found
    for i in range(len(letters) + 1):
        for ch in INSERTIONS:
            if add(letters[:i] + [ch] + letters[i:]):
                return found
    return found


def word_phrase(cands):
    """PinyinSpellingCorrection.phrase(in:)."""
    if not cands:
        return None
    f = cands[0]
    if f["covers"] and not f["sentence"] and f["quality"] >= 0.9 and len(f["genuine"]) >= 2:
        return f
    return None


def abbreviation_count(letters, full=None):
    n = len(letters)
    fewest = [0] + [None] * n
    for end in range(1, n + 1):
        for start in range(max(0, end - 6), end):
            if fewest[start] is None:
                continue
            piece = "".join(letters[start:end])
            if piece in SYLLABLES:
                cost = 0
            elif piece in ABBREVIATIONS and not (full and full[0] < end and start < full[1]):
                cost = 1
            else:
                continue
            v = fewest[start] + cost
            if fewest[end] is None or v < fewest[end]:
                fewest[end] = v
    return fewest[n]


def sentence_spellings(text):
    """PinyinSpellingCorrection.sentenceSpellings: [(spelling, edit)]."""
    letters = list(text)
    typed = abbreviation_count(letters)
    if typed is None:
        return []
    found, seen = [], {text}

    def add(cand, edit, lo, hi):
        t = "".join(cand)
        clamped = (max(0, lo), min(len(cand), hi))
        if t in seen:
            return
        seen.add(t)
        count = abbreviation_count(cand, clamped if clamped[0] < clamped[1] else None)
        if count is not None and count <= typed:
            found.append((t, edit, count))
        elif count is None:
            pass

    for i in range(len(letters) - 1):
        if letters[i] != letters[i + 1]:
            c = letters[:]
            c[i], c[i + 1] = c[i + 1], c[i]
            add(c, "swap", i, i + 2)
    for i in range(len(letters)):
        for nb in NEIGHBOURS.get(letters[i], ()):
            c = letters[:]
            c[i] = nb
            add(c, "neighbour", i, i + 1)
    for i in range(len(letters) - 1):
        add(letters[:i] + letters[i + 1:], "drop", i - 1, i + 1)
    for i in range(len(letters) + 1):
        for ch in SENTENCE_INSERTIONS:
            add(letters[:i] + [ch] + letters[i:], "insert", i, i + 1)
    fixes_one = any(f[2] < typed for f in found)
    return [(f[0], f[1]) for f in found if not fixes_one or f[2] < typed]


def correction_windows(tokens, spans, slack):
    """ChineseSentenceCorrection.windows: letter ranges around the two weakest tokens, or None."""
    if spans is None or sum(len(t) for t, _ in tokens) != len(spans):
        return None
    placed, ch = [], 0
    for t, lp in tokens:
        k = len(t)
        if k > 0:
            cov = spans[ch:ch + k]
            placed.append(((cov[0][0], cov[-1][1]), lp))
        ch += k
    if not placed:
        return None
    order = sorted(range(len(placed)), key=lambda i: (placed[i][1], i))[:2]
    return [(placed[i][0][0] - slack, placed[i][0][1] + slack) for i in order]


# ---------------------------------------------------------------- the session

@dataclass
class Shown:
    input: str
    text: str
    preedit: str


@dataclass
class Outcome:
    shown: list                    # display texts, in order
    lead_before: str = None        # first candidate before pause generation
    generated: list = field(default_factory=list)
    generated_leads: bool = False
    path: str = ""                 # "unified", "ranked", "" (no generation)
    corrections: list = field(default_factory=list)
    correction_leads: bool = False


class Simulator:
    def __init__(self, rime, model, lexicon, tuning, correction=None, corrections=True, race="generation",
                 lex_matcher=None, max_lex_words=6):
        self.rime, self.model, self.lexicon, self.t = rime, model, lexicon, tuning
        self.ct = correction or CorrectionTuning()
        self.corrections, self.race = corrections, race
        self.index = VimeIndex(model.sp, lexicon)
        self.lex_matcher = lex_matcher
        self.max_lex_words = max_lex_words

    def _prompt_ctx(self, keys, context, texts):
        if self.lex_matcher is None:
            return context
        matched = self.lex_matcher.match(keys, self.max_lex_words)
        if not matched:
            return context
        from vimeml.posttraining import zh_lexicon
        max_cand = max((len(self.model.sp.encode(t)) for t in texts), default=0)
        budget = max(16, CONTEXT_LENGTH - max_cand)
        ctx, _, _ = zh_lexicon.prompt_context(self.model.sp, matched, context, budget)
        return ctx

    def generate(self, keys, context):
        if not self.index.reachable(keys)[0]:
            return []
        if self.lex_matcher is not None:
            matched = self.lex_matcher.match(keys, self.max_lex_words)
            if matched:
                from vimeml.posttraining import zh_lexicon
                need_out = min(48, len(keys.replace("'", "")) // 2 + 10)
                budget = max(16, zh_search.LIMIT - len(self.model.sp.encode(keys)) - 5 - need_out)
                context, _, _ = zh_lexicon.prompt_context(self.model.sp, matched, context, budget)
        results, _ = zh_search.search(self.model.backend, self.model.sp, self.index, keys, context, mode="task",
                                      beam=16, topk=10)
        return [(text, score, len(ids)) for text, score, ids in results]

    def run(self, keys, left=""):
        context = sentence_context(left)
        states = self.rime.type(keys)
        shown = None
        lead_slot = None
        for st in states:
            cands = st["candidates"]
            run = sentence_run(cands)
            order = rime_order(len(cands), run)
            sentences, others = make_slots(cands, run)
            stitched, stitched_lead = None, False
            if self.t.ranking and len(sentences) + len(others) > 1:
                prior = shown if (shown and len(st["input"]) > len(shown.input)
                                  and st["input"].startswith(shown.input)) else None
                kept = kept_by(prior.text[:-1], cands, run) if prior else {}
                stitch = self.stitch(st, run, kept, prior) if sentences else None
                if stitch:
                    settled, spelling = stitch
                    rest = next((c for c in self.rime.lookup(spelling, 4)["candidates"]
                                 if c["covers"] and has_ideograph(c["genuine"])), None)
                    if rest is not None:
                        g = settled + rest["genuine"]
                        if g not in {c["genuine"] for c in cands}:
                            stitched = (settled + rest["text"], g)
                texts = [cands[i]["genuine"] for i in sentences + others] + ([stitched[1]] if stitched else [])
                scores = self.model.scores(self._prompt_ctx(st["input"], context, texts), texts)
                if scores is not None and all(map(math.isfinite, scores)):
                    rs = scores[:len(sentences) + len(others)]
                    order = model_order(len(cands), run, sentences, others, rs, kept)
                    lead = order[0] if order else None
                    if stitched and lead in sentences:
                        best = max(rs[p] - SENTENCE_PLACE_PENALTY * p + KEEP_BONUS * kept.get(i, 0)
                                   for p, i in enumerate(sentences))
                        stitched_lead = scores[-1] + KEEP_BONUS - STITCH_COST > best
            # show(): the first slot anchors the next key
            if stitched_lead:
                shown = Shown(st["input"], stitched[1], st["preedit"])
                lead_slot = ("stitched", stitched)
            elif order:
                c = cands[order[0]]
                shown = Shown(st["input"], c["genuine"], st["preedit"]) if c["sentence"] else None
                lead_slot = ("rime", order[0])
            else:
                shown, lead_slot = None, None
        last = states[-1]
        cands = last["candidates"]
        rime_texts = [cands[i]["text"] for i in order]
        lead_text = (stitched[0] if stitched_lead else (rime_texts[0] if rime_texts else None))
        if self.corrections:
            words = self.word_corrections(last)
            sentence = self.sentence_correction(last, cands, order, context)
        else:
            words, sentence = [], None
        trace = {"rime_texts": rime_texts, "lead_before": lead_text,
                 "rime_lead": cands[order[0]]["text"] if order else None,
                 "stitched": stitched[0] if stitched_lead else None,
                 "words": words, "sentence": list(sentence) if sentence else None,
                 "pause": self.collect_pause(last, cands, order, stitched if stitched_lead else None, context)
                 if self.t.generation else None}
        return finish(trace, self.t, self.race), trace

    def word_corrections(self, st):
        """scheduleCorrections + finishCorrections: up to two dictionary words one edit away."""
        keys = st["input"]
        cands = st["candidates"]
        if not wants_word_correction(keys, cands[0] if cands else None):
            return []
        spellings = word_spellings(keys)
        if not spellings:
            return []
        seen, phrases = set(), []
        for k, r in enumerate(self.rime.lookups(spellings, 4)):
            ph = word_phrase(r["candidates"])
            if ph is not None and ph["text"] not in seen:
                seen.add(ph["text"])
                phrases.append((k, ph))
        phrases.sort(key=lambda x: (-x[1]["quality"], x[0]))
        return [ph["text"] for _, ph in phrases[:SHOWN_CORRECTIONS]]

    def sentence_correction(self, st, cands, order, context):
        """scheduleSentenceCorrection ... ChineseSentenceCorrection.decide: (text, leads) or None."""
        keys = st["input"]
        if len(keys) not in LETTERS or not all("a" <= c <= "z" for c in keys) or not order:
            return None
        literal = cands[order[0]]
        if not (literal["covers"] and has_ideograph(literal["genuine"])):
            return None
        text = literal["genuine"]
        lm_ctx = self._prompt_ctx(keys, context, [text])
        tokens = self.model.token_scores(lm_ctx, text)
        if tokens is None:
            return None
        score = sum(lp for _, lp in tokens)
        ct = self.ct
        windows = correction_windows(tokens, self.lexicon.letter_spans(text, keys), ct.slack)
        found = []
        for spelling, edit in sentence_spellings(keys):
            if windows is not None:
                at = 0
                while at < min(len(keys), len(spelling)) and keys[at] == spelling[at]:
                    at += 1
                if not any(lo <= at <= hi for lo, hi in windows):
                    continue
            found.append((spelling, edit))
        found = found[:ct.spellingLimit]
        if not found:
            return None
        edits = {}
        for spelling, edit in found:
            edits.setdefault(spelling, edit)
        seen, options = {text}, []
        for (spelling, _), r in zip(found, self.rime.lookups([f[0] for f in found], 8)):
            edit = edits.get(spelling)
            usable = [c for c in r["candidates"] if c["covers"] and has_ideograph(c["genuine"])][:ct.perSpelling]
            for rank, c in enumerate(usable):
                if c["genuine"] in seen:
                    continue
                seen.add(c["genuine"])
                options.append((c, getattr(ct, edit) + 0.1 * rank))
        if not options:
            return None
        scores = self.model.scores(self._prompt_ctx(keys, context, [c["genuine"] for c, _ in options]),
                                   [c["genuine"] for c, _ in options], shared_start=False)
        if scores is None:
            return None
        best = None
        for k, ((c, penalty), sc) in enumerate(zip(options, scores)):
            if math.isfinite(sc):
                gain = sc - penalty - score
                if best is None or gain > best[1]:
                    best = (c, gain)
        if best is None or not best[1] > ct.showMargin:
            return None
        g = best[0]["genuine"]
        only_end = sum(1 for _ in __import__("itertools").takewhile(lambda ab: ab[0] == ab[1], zip(g, text))) \
            >= len(text) - 1
        return best[0]["text"], best[1] > ct.leadMargin and not only_end

    def stitch(self, st, run, kept, prior):
        """ChineseInputSession.stitch."""
        if not run or any(v >= 1 for v in kept.values()) or prior is None:
            return None
        if not all("a" <= c <= "z" for c in st["input"]):
            return None
        settled = prior.text[:-1]
        if not settled or not all(map(is_ideographic, settled)):
            return None
        syllables = [s for s in prior.preedit.replace("'", " ").split(" ") if s]
        if len(syllables) <= len(settled) or "".join(syllables) != prior.input:
            return None
        letters = sum(len(s) for s in syllables[:len(settled)])
        return settled, st["input"][letters:]

    def current_lead(self, cands, order, stitched):
        """currentGenerationLead: (simplified text or None, protected), or None for no generation."""
        if stitched is not None:
            return stitched[1], False
        if not order:
            return None
        c = cands[order[0]]
        if c["covers"]:
            if not has_ideograph(c["genuine"]):
                return None
            return c["genuine"], c["user"] or not c["sentence"]
        return None, c["user"]

    def collect_pause(self, st, cands, order, stitched, context):
        """Everything ChineseSentenceGeneration's decisions read, for any Tuning: generated sentences with
        task and lm scores, plus the lead and up to RIME_POOL_MAX Rime sentences task-scored for the pool."""
        keys = st["input"]
        if len(keys) not in LETTERS or not all("a" <= c <= "z" for c in keys):
            return None
        lead_info = self.current_lead(cands, order, stitched)
        if lead_info is None:
            return None
        lead, protected = lead_info
        gen = self.generate(keys, context)
        if not gen:
            return None
        texts = [g[0] for g in gen]
        lm_cands = texts + ([lead] if lead is not None and lead not in texts else [])
        lm = self.model.scores(self._prompt_ctx(keys, context, lm_cands), lm_cands)
        trace = {"keys": keys, "lead": lead, "protected": bool(protected), "full": is_full_syllables(keys),
                 "gen": [list(g) for g in gen], "lm": lm, "current": None, "tolerated": False, "extras": []}
        if lead is None or lm is None:
            return trace
        appended = lead not in texts
        trace["current"] = lm[-1] if appended else lm[texts.index(lead)]
        trace["tolerated"] = self.lexicon.letter_spans(lead, keys) is None
        gen_ctx = context
        if self.lex_matcher is not None:
            matched = self.lex_matcher.match(keys, self.max_lex_words)
            if matched:
                from vimeml.posttraining import zh_lexicon
                need_out = min(48, len(keys.replace("'", "")) // 2 + 10)
                budget = max(16, zh_search.LIMIT - len(self.model.sp.encode(keys)) - 5 - need_out)
                gen_ctx, _, _ = zh_lexicon.prompt_context(self.model.sp, matched, context, budget)
        prompt = [zh_search.BOS, zh_search.CTX] + (self.model.encode(gen_ctx, MARKERS) or []) \
            + [zh_search.READ] + self.model.sp.encode(keys) + [zh_search.OUT]
        seen, extras = set(texts), []
        rime = [cands[i]["genuine"] for i in order if cands[i]["covers"]][:RIME_POOL_MAX]
        for k, text in [(-1, lead)] + list(enumerate(rime)):
            if text not in seen:
                seen.add(text)
                extras.append((k, text))
        task = self.model.task_scores([x for _, x in extras], prompt)
        for (k, x), s in zip(extras, task):
            if s:
                score = self.model.scores(self._prompt_ctx(keys, context, [x]), [x])
                trace["extras"].append([x, s[0], s[1], k, score[0] if score else None])
        return trace

    @staticmethod
    def place(rime_texts, lead_text, generated, gen_leads, corrections, corr_leads, stitched_text):
        """ChineseCandidateList.slots: generated sentences, then corrections, then a stitched lead.
        lead_text = the first Rime candidate's display text (None when Rime shows nothing)."""
        order = lead_text is not None
        slots = [("r", p, x) for p, x in enumerate(rime_texts)]
        if generated and order:
            moved = set(generated)
            slots = [x for x in slots if x[1] == 0 or x[2] not in moved]
            shown = [("g", k, g) for k, g in enumerate(generated) if g != lead_text]
            if gen_leads and not corr_leads and shown and shown[0][1] == 0:
                slots.insert(0, shown[0])
                pos = min(2, len(slots))
                slots[pos:pos] = shown[1:]
            else:
                pos = min(1, len(slots))
                slots[pos:pos] = shown
        if corrections and order:
            moved = set(corrections)
            slots = [x for x in slots if not ((x[0] == "r" and x[1] != 0 and x[2] in moved)
                                              or (x[0] == "g" and corr_leads and x[2] in moved))]
            shown_generated = {x[2] for x in slots if x[0] == "g"}
            shown = [("c", k, c) for k, c in enumerate(corrections) if c != lead_text and c not in shown_generated]
            if corr_leads and shown and shown[0][1] == 0:
                slots.insert(0, shown[0])
                pos = min(2, len(slots))
                slots[pos:pos] = shown[1:]
            else:
                pos = min(1, len(slots))
                slots[pos:pos] = shown
        if stitched_text is not None:
            slots.insert(0, ("m", 0, stitched_text))
        return [x[2] for x in slots]


# ---------------------------------------------------------------- runner

def cases(records, kinds):
    for r in records:
        if "full" in kinds:
            yield r, "full", r["full_input"]
        abbreviations = r.get("abbreviations") or []
        if "all" in kinds:
            for k, a in enumerate(abbreviations):
                yield r, f"abbr{k}", a["input"]
        else:
            for k, a in enumerate(abbreviations):
                if f"abbr{k}" in kinds or (k == 0 and "first" in kinds):
                    yield r, f"abbr{k}", a["input"]


def wsl_path(path):
    p = Path(path).resolve()
    drive = p.drive.rstrip(":").lower()
    return f"/mnt/{drive}" + p.as_posix()[len(p.drive):] if drive else p.as_posix()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--rime-home", default="~/vimerime", help="WSL folder with build/libvimerime.so and RimeData")
    ap.add_argument("--kinds", default="full,first")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tuning", default="")
    ap.add_argument("--correction-tuning", default="", help="ChineseSentenceCorrection.Tuning, e.g. leadMargin=6")
    ap.add_argument("--no-corrections", action="store_true", help="skip word and sentence corrections")
    ap.add_argument("--race", choices=("correction", "generation"), default="generation",
                    help="which pause result lands first when both would lead")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--userdb", help="Rime user dictionary text (phrase<TAB>syllables<TAB>commits) merged "
                                     "before Rime starts, like imported learned words / cell dictionaries")
    ap.add_argument("--lexicon-prompt", help="optional user dictionary TSV for model prefix prompting (no Rime change)")
    ap.add_argument("--max-lex-words", type=int, default=6)
    args = ap.parse_args()

    tuning = Tuning().update(args.tuning)
    server = wsl_path(Path(__file__).resolve().parent / "rime_server.py") if os.name == "nt" \
        else str(Path(__file__).resolve().parent / "rime_server.py")
    shell = f"cd {args.rime_home} && python3 {server} build/libvimerime.so RimeData"
    if args.userdb:
        shell += " " + (wsl_path(args.userdb) if os.name == "nt" else str(Path(args.userdb).resolve()))
    rime = RimeClient(["wsl", "-e", "bash", "-lc", shell] if os.name == "nt" else ["bash", "-lc", shell])
    model = Model(args.checkpoint, args.tokenizer, args.device)
    lexicon = Lexicon(rime.readings())
    lex_matcher = None
    if args.lexicon_prompt:
        from vimeml.posttraining import zh_lexicon
        from vimeml.posttraining.zh_readings import ReadingTable
        readings_path = ROOT / "outputs/zh-readings/dict/vime_pinyin.dict.yaml"
        lex_matcher = zh_lexicon.LexiconMatcher.from_userdb(args.lexicon_prompt, ReadingTable(readings_path))
    correction = CorrectionTuning()
    for item in filter(None, args.correction_tuning.split(",")):
        name, value = item.split("=", 1)
        setattr(correction, name, type(getattr(correction, name))(float(value)))
    sim = Simulator(rime, model, lexicon, tuning, correction, not args.no_corrections, args.race,
                    lex_matcher=lex_matcher, max_lex_words=args.max_lex_words)

    with open(args.records, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    todo = list(cases(records, set(args.kinds.split(","))))
    if args.limit:
        todo = todo[:args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    totals = {}
    started = time.time()
    with open(out_dir / "cases.jsonl", "w", encoding="utf-8", newline="\n") as f, \
            open(out_dir / "traces.jsonl", "w", encoding="utf-8", newline="\n") as tf:
        for n, (r, kind, keys) in enumerate(todo, 1):
            o, trace = sim.run(keys, r.get("context", ""))
            target = r["text"]
            tf.write(json.dumps({"id": r["id"], "kind": kind, "input": keys, "target": target, "trace": trace},
                                ensure_ascii=False) + "\n")
            rank = next((k + 1 for k, x in enumerate(o.shown) if x == target), None)
            row = {"id": r["id"], "kind": kind, "input": keys, "rank": rank, "top": o.shown[:5],
                   "lead_before": o.lead_before, "generated": o.generated, "generated_leads": o.generated_leads,
                   "path": o.path, "lead_before_hit": o.lead_before == target,
                   "corrections": o.corrections, "correction_leads": o.correction_leads}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            group = "full" if kind == "full" else "abbr"
            s = totals.setdefault(group, {"n": 0, "top1": 0, "top3": 0, "before1": 0})
            s["n"] += 1
            s["top1"] += rank == 1
            s["top3"] += rank is not None and rank <= 3
            s["before1"] += row["lead_before_hit"]
            if n % 100 == 0:
                print(f"{n}/{len(todo)} {time.time() - started:.0f}s", file=sys.stderr, flush=True)
    rime.close()
    summary = {"checkpoint": str(args.checkpoint), "tuning": vars(tuning), "correction": vars(correction),
               "corrections": not args.no_corrections, "race": args.race, "userdb": args.userdb, "kinds": args.kinds,
               "seconds": round(time.time() - started, 1), "groups": {
                   g: dict(s, top1_rate=round(s["top1"] / s["n"], 4), top3_rate=round(s["top3"] / s["n"], 4),
                           before1_rate=round(s["before1"] / s["n"], 4)) for g, s in totals.items()}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["groups"], indent=1))


if __name__ == "__main__":
    main()
