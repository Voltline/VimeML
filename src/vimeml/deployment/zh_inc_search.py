"""Online causal incremental decoding (single-branch syllable-consensus sliding [CTX]).

Portable deployment module for vimeml-zh-v2-20m (`inc-kl-r2` and `rs-p05`). Implements:
- Zero-oracle minimum-unit syllable cutting (`min_syllable_cuts`)
- Exact DP character-to-key alignment (`align_chars_to_keys`)
- `<CONT>` single-byte continuation token resolution (`resolve_cont_id`, ID 37 in the 12K vocab)
- Keystroke-level constrained beam search with warm-beam pruning (`search_step`)
- Single-branch consensus sliding `[CTX]` decoder (`TrajectoryDecoder`)
- O(1) commit-boundary snapshot stack for backspace rollback (`SnapshotStackDecoder`)
- Trajectory stability metrics (`trajectory_metrics`)
"""
from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from vimeml.deployment import zh_search as zs
from vimeml.posttraining.zh_readings import ReadingTable

BOS_ID = 2
EOS_ID = 3
CTX_ID = 4
PY_ID = 5
OUT_ID = 6
CONTROL_IDS = (4, 5, 6)
CONTEXT_LIMIT = 128

# Single-byte piece <0x1D> (distinct from zh_lexicon's \x1e / \x1f) used for <CONT>.
CONT_CHAR = "\x1d"


def resolve_cont_id(sp) -> int:
    """Verify CONT_CHAR maps to a single byte piece outside special/control IDs."""
    ids = sp.encode(CONT_CHAR)
    if len(ids) != 1 or not sp.is_byte(ids[0]) or ids[0] in (0, 1, BOS_ID, EOS_ID, *CONTROL_IDS):
        raise ValueError(f"CONT_CHAR={CONT_CHAR!r} mapped to unexpected piece ids: {ids}")
    return int(ids[0])


def build_char_spellings_map(
    table: ReadingTable,
) -> tuple[dict[str, set[str]], dict[str, list[str]], set[str], set[str]]:
    """Collect per-character valid spellings across 1-char and multi-char entries.

    Returns:
      char_map: char -> set of valid spellings (full + zh/ch/sh/first-letter initials)
      spelling_to_chars: spelling -> list of characters sorted by descending unigram weight
      valid_syllables: set of valid full pinyin syllables
      valid_initials: set of valid initials (first letters and zh/ch/sh)
    """
    char_readings: dict[str, set[str]] = defaultdict(set)
    char_weights: dict[str, float] = defaultdict(float)
    for word, entries in table.words.items():
        wlen = len(word)
        for syls, weight in entries:
            if len(syls) != wlen:
                continue
            for ch, syl in zip(word, syls):
                char_readings[ch].add(syl)
            if wlen == 1:
                char_weights[word] = max(char_weights[word], float(weight))

    char_map: dict[str, set[str]] = {}
    sp_buckets: dict[str, set[str]] = defaultdict(set)
    valid_initials: set[str] = set()
    for ch, rs in char_readings.items():
        sps = set(zs.char_spellings(rs).keys())
        char_map[ch] = sps
        for s in sps:
            sp_buckets[s].add(ch)
        for r in rs:
            valid_initials.add(r[0])
            if r[:2] in ("zh", "ch", "sh"):
                valid_initials.add(r[:2])

    spelling_to_chars = {
        sp: sorted(chars, key=lambda c: (-char_weights.get(c, 0.0), c))
        for sp, chars in sp_buckets.items()
    }
    return char_map, spelling_to_chars, set(table.syllables), valid_initials


def align_chars_to_keys(keys: str, output: str, char_map: dict[str, set[str]]) -> list[int] | None:
    """Exact DP returning cumulative key end positions [p_1, ..., p_M] for each char in output.

    Allows optional "'" before vowel-initial spellings (a/e/o) when p > 0.
    Prefers longer (full-syllable) matches on tie so full pinyin aligns unambiguously.
    """
    m = len(output)
    n = len(keys)
    if m == 0 or n == 0:
        return None
    neg_inf = -1
    dp = [[neg_inf] * (n + 1) for _ in range(m + 1)]
    back: list[list[int | None]] = [[None] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0
    for i in range(m):
        sps = char_map.get(output[i])
        if not sps:
            return None
        row = dp[i]
        nxt = dp[i + 1]
        nback = back[i + 1]
        for p in range(n):
            cur = row[p]
            if cur == neg_inf:
                continue
            starts = [p]
            if p > 0 and keys[p] == "'" and p + 1 < n:
                starts.append(p + 1)
            for s in starts:
                max_e = min(n, s + 6)
                for e in range(s + 1, max_e + 1):
                    if s > p and keys[s] not in ("a", "e", "o"):
                        continue
                    seg = keys[s:e]
                    if seg in sps:
                        cand_score = cur + (e - s) * 10 + (1 if len(seg) > 1 else 0)
                        if cand_score > nxt[e]:
                            nxt[e] = cand_score
                            nback[e] = p
    if dp[m][n] == neg_inf:
        return None
    ends = [0] * m
    cur_p = n
    for i in range(m, 0, -1):
        ends[i - 1] = cur_p
        prev_p = back[i][cur_p]
        if prev_p is None:
            return None
        cur_p = prev_p
    if cur_p != 0:
        return None
    return ends


def min_syllable_cuts(keys: str, valid_syllables: set[str], valid_initials: set[str]) -> list[int]:
    """Pure-keys (zero-oracle) minimum-unit segmentation DP.

    Full syllable cost = 1.0 - 1e-4 * len, initial (zh/ch/sh or 1-letter) cost = 1.35,
    "'" cost = 0.0, fallback single-character advance cost = 3.0.
    Returns monotonically increasing cumulative key offsets [c_1, ..., c_S] with c_S == len(keys).
    """
    n = len(keys)
    if n == 0:
        return []
    inf = math.inf
    dp = [inf] * (n + 1)
    back: list[tuple[int, bool] | None] = [None] * (n + 1)
    dp[0] = 0.0
    for p in range(n):
        cur = dp[p]
        if cur == inf:
            continue
        if keys[p] == "'":
            if cur < dp[p + 1]:
                dp[p + 1] = cur
                back[p + 1] = (p, False)
            continue
        max_e = min(n, p + 6)
        for e in range(p + 1, max_e + 1):
            seg = keys[p:e]
            if "'" in seg:
                break
            cost = None
            if seg in valid_syllables:
                cost = 1.0 - 1e-4 * len(seg)
            elif e - p <= 2 and seg in valid_initials:
                cost = 1.35
            if cost is not None:
                val = cur + cost
                if val < dp[e]:
                    dp[e] = val
                    back[e] = (p, True)
        val = cur + 3.0
        if val < dp[p + 1]:
            dp[p + 1] = val
            back[p + 1] = (p, True)

    cuts: list[int] = []
    cur_p = n
    while cur_p > 0:
        entry = back[cur_p]
        if entry is None:
            break
        prev_p, emit = entry
        if emit:
            cuts.append(cur_p)
        cur_p = prev_p
    cuts.reverse()
    return cuts


def _trim_reachable(keys: str, index: zs.Index) -> str:
    """Handle trailing apostrophes or unreachable partial key endings causally."""
    k = keys.rstrip("'")
    if not k:
        return ""
    if index.reachable(k)[0]:
        return k
    for drop in range(1, min(4, len(k))):
        cand = k[:-drop].rstrip("'")
        if cand and index.reachable(cand)[0]:
            return cand
    return ""


def _rescore_candidates(
    model,
    sp,
    context: str,
    cands: list[str],
    device: str,
    timeout_fallback: bool = True,
) -> tuple[list[float] | None, int]:
    if not cands:
        return None, 0
    max_c = max(len(sp.encode(c)) for c in cands)
    resc_toks = len(cands) * max_c
    try:
        from vimeml.benchmarks.zh13_lm_scores import score_item

        scores = score_item(model, sp, context, cands, device)["scores"]
        return scores, resc_toks
    except ValueError:
        return (None, 0) if timeout_fallback else (None, resc_toks)


def _rank_candidates(
    cands: list[str],
    gen_scores: list[float],
    prior_scores: list[float] | None,
    lam: float,
    hysteresis_eta: float = 0.0,
    prev_prefix: str = "",
    committed_text: str = "",
) -> list[tuple[str, float, float]]:
    """Return [(text, combined_score_with_hyst, raw_combined_score)] sorted descending."""
    if not cands:
        return []
    out = []
    for i, t in enumerate(cands):
        raw = gen_scores[i] + (lam * prior_scores[i] if (prior_scores is not None and lam != 0.0) else 0.0)
        eff = raw
        if hysteresis_eta > 0.0 and prev_prefix:
            if (committed_text + t).startswith(prev_prefix):
                eff += hysteresis_eta
        out.append((t, eff, raw))
    out.sort(key=lambda x: -x[1])
    return out


def search_step(
    backend,
    sp,
    index: zs.Index,
    keys: str,
    context: str = "",
    mode: str = "task",
    end_mode: str = "eos",
    cont_id: int | None = None,
    beam: int = 16,
    topk: int = 10,
    warm_prefixes: set[tuple[int, ...]] | None = None,
    warm_tail_pos: int = 0,
    warm_keep: int = 5,
    free_keep: int = 2,
    prefill_ext_override: int | None = None,
    cont_bias: float = 0.0,
    tail_beam: int = 0,
) -> tuple[list[tuple[str, float, tuple[int, ...]]], dict[str, int]]:
    """Single keystroke constrained search with end_mode and optional warm-beam pruning."""
    stats = {"prefill_toks": 0, "decode_calls": 0, "decode_rows": 0}
    base = zs.prompt_ids(sp, keys, context, mode)
    ok = index.reachable(keys)
    if not ok[0] or len(base) >= CONTEXT_LIMIT:
        return [], stats

    n = len(keys)
    room = CONTEXT_LIMIT - len(base)
    stats["prefill_toks"] = len(base) if prefill_ext_override is None else prefill_ext_override
    groups: dict[int, list] = {}

    def moves_at(pos: int):
        g = groups.get(pos)
        if g is None:
            g = groups[pos] = []
            for end in range(pos + 1, min(n, pos + index.max_len) + 1):
                if ok[end]:
                    tids = list(index.by_spelling.get(keys[pos:end], ()))
                    if tids:
                        g.append((end, tids, np.array(tids, dtype=np.int64)))
        return g

    logits, state = backend.prefill(base)
    root_lp = zs.log_softmax(logits)
    buckets: dict[int, list] = {}
    done: dict[str, tuple[float, tuple[int, ...]]] = {}

    def finish(toks: tuple[int, ...], score: float):
        text = sp.decode(list(toks))
        if score > done.get(text, (-math.inf,))[0]:
            done[text] = (score, toks)

    def expand(toks: tuple[int, ...], score: float, lp, st, pos: int):
        if len(toks) + 1 >= room:
            return
        for end, tids, arr in moves_at(pos):
            values = lp[arr].astype(np.float64) + score
            buckets.setdefault(end, []).append((toks, st, tids, values))

    def best(chunks, pos: int):
        eff_beam = tail_beam if (tail_beam > 0 and any(len(c[0]) >= 1 for c in chunks)) else beam
        values = np.concatenate([c[3] for c in chunks]) if len(chunks) > 1 else chunks[0][3]
        owner = np.repeat(np.arange(len(chunks)), [len(c[2]) for c in chunks])
        start = np.cumsum([0] + [len(c[2]) for c in chunks])
        order = np.argsort(-values, kind="stable")

        use_warm = bool(warm_prefixes) and pos <= warm_tail_pos
        if not use_warm:
            kept, seen = [], set()
            for lo in range(0, len(order), 4 * eff_beam):
                for i in order[lo:lo + 4 * eff_beam].tolist():
                    c = int(owner[i])
                    toks, st, tids, _ = chunks[c]
                    tid = tids[i - int(start[c])]
                    child = toks + (tid,)
                    if child not in seen:
                        seen.add(child)
                        kept.append((child, float(values[i]), st, tid))
                        if len(kept) == eff_beam:
                            return kept
            return kept

        warm_kept, free_kept, seen = [], [], set()
        limit = warm_keep + free_keep
        max_scan = min(len(order), 8 * eff_beam)
        for i in order[:max_scan].tolist():
            c = int(owner[i])
            toks, st, tids, _ = chunks[c]
            tid = tids[i - int(start[c])]
            child = toks + (tid,)
            if child in seen:
                continue
            seen.add(child)
            entry = (child, float(values[i]), st, tid)
            if child in warm_prefixes and len(warm_kept) < warm_keep:
                warm_kept.append(entry)
            elif len(free_kept) < free_keep:
                free_kept.append(entry)
            if len(warm_kept) + len(free_kept) >= limit and len(warm_kept) >= min(warm_keep, len(warm_prefixes)):
                break
        merged = warm_kept + free_kept
        merged.sort(key=lambda x: -x[1])
        return merged[:eff_beam]

    expand((), 0.0, root_lp, state, 0)
    for pos in range(1, n + 1):
        chunks = buckets.pop(pos, None)
        if not chunks:
            continue
        kept = best(chunks, pos)
        if not kept:
            continue
        if pos == n and end_mode == "none":
            for toks, score, _, _ in kept:
                finish(toks, score)
            break
        out, states = backend.decode([h[3] for h in kept], [h[2] for h in kept])
        lps = zs.log_softmax(out)
        stats["decode_calls"] += 1
        stats["decode_rows"] += len(kept)
        for r, (toks, score, _, _) in enumerate(kept):
            if pos == n:
                if end_mode == "eos":
                    finish(toks, score + float(lps[r][EOS_ID]))
                elif end_mode == "cont_or_eos":
                    if cont_id is None:
                        raise ValueError("cont_or_eos requires cont_id")
                    end_lp = float(np.logaddexp(lps[r][EOS_ID], lps[r][cont_id] + cont_bias))
                    finish(toks, score + end_lp)
                else:
                    finish(toks, score)
            else:
                expand(toks, score, lps[r], states[r], pos)
    ranked = sorted(((t, s, ids) for t, (s, ids) in done.items()), key=lambda x: -x[1])[:topk]
    return ranked, stats


@dataclass
class PolicyConfig:
    name: str
    mode: str = "task"
    end_mode: str = "eos"
    beam: int = 16
    topk: int = 10
    lam: float = 1.6
    hysteresis_eta: float = 0.0
    warm_beam: bool = False
    warm_tail_syls: int = 3
    max_active_syls: int = 0
    min_lookahead_syls: int = 3
    commit_margin: float = 0.8
    cont_bias: float = 0.0
    allow_forced_commit: bool = True
    max_ctx_branches: int = 1
    rescore_top_k: int = 0
    rescore_skip_margin: float = 0.0
    tail_beam: int = 0


POLICIES: dict[str, PolicyConfig] = {
    "rsp05_cons_s6": PolicyConfig(
        name="rsp05_cons_s6",
        mode="task",
        end_mode="eos",
        max_active_syls=6,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
    ),
    "rsp05_cons_s7": PolicyConfig(
        name="rsp05_cons_s7",
        mode="task",
        end_mode="eos",
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
    ),
    "inc_kl_r2_cons_s6": PolicyConfig(
        name="inc_kl_r2_cons_s6",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        max_active_syls=6,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
    ),
    "inc_kl_r2_cons_s7": PolicyConfig(
        name="inc_kl_r2_cons_s7",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
    ),
    "inc_kl_r2_cons_s7_b12_g4": PolicyConfig(
        name="inc_kl_r2_cons_s7_b12_g4",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        beam=12,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
        rescore_top_k=4,
        rescore_skip_margin=3.5,
    ),
    "inc_kl_r2_cons_s7_b12to8_g4": PolicyConfig(
        name="inc_kl_r2_cons_s7_b12to8_g4",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        beam=12,
        tail_beam=8,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
        rescore_top_k=4,
        rescore_skip_margin=3.5,
    ),
    "inc_kl_r2_cons_s6_b12_g4": PolicyConfig(
        name="inc_kl_r2_cons_s6_b12_g4",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        beam=12,
        max_active_syls=6,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
        rescore_top_k=4,
        rescore_skip_margin=3.5,
    ),
    "inc_kl_r2_cons_s7_b10_g4_m25": PolicyConfig(
        name="inc_kl_r2_cons_s7_b10_g4_m25",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        beam=10,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
        rescore_top_k=4,
        rescore_skip_margin=2.5,
    ),
    "inc_kl_r2_cons_s7_lam0": PolicyConfig(
        name="inc_kl_r2_cons_s7_lam0",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        lam=0.0,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
    ),
    "inc_kl_r2_cons_s7_b12_lam0": PolicyConfig(
        name="inc_kl_r2_cons_s7_b12_lam0",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        beam=12,
        lam=0.0,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
    ),
    "v3_cons_s6": PolicyConfig(
        name="v3_cons_s6",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        max_active_syls=6,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
    ),
    "v3_cons_s7": PolicyConfig(
        name="v3_cons_s7",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
    ),
    "v3_s7_b12_g4": PolicyConfig(
        name="v3_s7_b12_g4",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        beam=12,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
        rescore_top_k=4,
        rescore_skip_margin=3.5,
    ),
    "v3_s7_b12to8_g4": PolicyConfig(
        name="v3_s7_b12to8_g4",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        beam=12,
        tail_beam=8,
        max_active_syls=7,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
        rescore_top_k=4,
        rescore_skip_margin=3.5,
    ),
    "v3_s6_b12_g4": PolicyConfig(
        name="v3_s6_b12_g4",
        mode="task",
        end_mode="cont_or_eos",
        cont_bias=-0.6,
        beam=12,
        max_active_syls=6,
        min_lookahead_syls=3,
        commit_margin=0.8,
        allow_forced_commit=False,
        warm_beam=True,
        warm_tail_syls=3,
        hysteresis_eta=0.6,
        rescore_top_k=4,
        rescore_skip_margin=3.5,
    ),
}


def named_policy(name: str) -> PolicyConfig:
    if name not in POLICIES:
        raise KeyError(f"Unknown incremental policy: {name} (choices: {sorted(POLICIES)})")
    return copy.deepcopy(POLICIES[name])


class TrajectoryDecoder:
    """Strictly online causal task-mode decoder with warm beam, hysteresis, and syllable sliding [CTX]."""

    def __init__(
        self,
        backend,
        sp,
        index: zs.Index,
        policy: PolicyConfig,
        base_context: str,
        char_map: dict[str, set[str]],
        valid_syls: set[str],
        valid_inits: set[str],
        cont_id: int | None = None,
    ):
        self.backend = backend
        self.sp = sp
        self.index = index
        self.policy = policy
        self.base_context = base_context
        self.char_map = char_map
        self.valid_syls = valid_syls
        self.valid_inits = valid_inits
        self.cont_id = cont_id

        self.committed_text = ""
        self.committed_key_pos = 0
        self.ctx_kv_ready = False
        self.prev_top1 = ""
        self.prev_tail_paths: list[tuple[int, ...]] = []

    def _try_slide_commit(
        self,
        active_keys: str,
        reranked: list[tuple[str, float, float]],
    ) -> int:
        """If active syllable count > max_active_syls, commit safe LCP prefix into [CTX]."""
        pol = self.policy
        if pol.max_active_syls <= 0 or not reranked:
            return 0
        cuts = min_syllable_cuts(active_keys, self.valid_syls, self.valid_inits)
        if len(cuts) <= pol.max_active_syls:
            return 0
        top_raw = max(r[2] for r in reranked)
        contenders = [r[0] for r in reranked if top_raw - r[2] <= pol.commit_margin]
        if not contenders:
            contenders = [reranked[0][0]]

        lcp = contenders[0]
        for c in contenders[1:]:
            k = 0
            lim = min(len(lcp), len(c))
            while k < lim and lcp[k] == c[k]:
                k += 1
            lcp = lcp[:k]
            if not lcp:
                break

        min_tail_start = cuts[max(0, len(cuts) - pol.min_lookahead_syls - 1)]
        best_cand = reranked[0][0]
        ends = align_chars_to_keys(active_keys, best_cand, self.char_map)
        if ends is None:
            return 0

        commit_chars = 0
        if lcp:
            for i in range(1, min(len(lcp), len(ends)) + 1):
                if ends[i - 1] <= min_tail_start:
                    commit_chars = i
                else:
                    break
        if commit_chars == 0 and pol.allow_forced_commit and len(cuts) >= pol.max_active_syls + 2:
            fallback_tail = cuts[max(0, len(cuts) - pol.min_lookahead_syls - 2)]
            for i in range(1, len(ends) + 1):
                if ends[i - 1] <= fallback_tail:
                    commit_chars = i
                else:
                    break
        if commit_chars <= 0:
            return 0

        piece_text = best_cand[:commit_chars]
        commit_key_end = ends[commit_chars - 1]
        while commit_key_end < len(active_keys) and active_keys[commit_key_end] == "'":
            commit_key_end += 1
        if commit_key_end <= 0 or commit_key_end >= len(active_keys):
            return 0

        self.committed_text += piece_text
        self.committed_key_pos += commit_key_end
        self.prev_tail_paths = []
        return len(self.sp.encode(piece_text))

    def _current_context(self, tail_keys: str) -> str:
        full_ctx = self.base_context + self.committed_text
        max_ctx_toks = max(0, CONTEXT_LIMIT - len(self.sp.encode(tail_keys)) - 36)
        ctx_ids = self.sp.encode(full_ctx)
        if len(ctx_ids) <= max_ctx_toks:
            return full_ctx
        keep = full_ctx
        while keep and len(self.sp.encode(keep)) > max_ctx_toks:
            keep = keep[max(1, len(keep) // 8):]
        return keep

    def step(self, raw_keys: str) -> tuple[str, dict[str, int]]:
        pol = self.policy
        active_raw = raw_keys[self.committed_key_pos:]
        active_keys = _trim_reachable(active_raw, self.index)
        stats = {
            "prefill_toks": 0,
            "decode_calls": 0,
            "decode_rows": 0,
            "rescore_toks": 0,
            "rescore_called": 0,
            "committed_chars": len(self.committed_text),
        }
        if not active_keys:
            return self.committed_text, stats

        ctx = self._current_context(active_keys)
        key_part_toks = len(self.sp.encode(active_keys)) + 2
        prefill_ext = (len(self.sp.encode(ctx)) + 2 + key_part_toks) if not self.ctx_kv_ready else key_part_toks
        self.ctx_kv_ready = True

        warm_prefixes: set[tuple[int, ...]] | None = None
        warm_tail_pos = 0
        if pol.warm_beam and self.prev_tail_paths:
            warm_prefixes = set()
            for pth in self.prev_tail_paths[:6]:
                for k in range(1, len(pth) + 1):
                    warm_prefixes.add(pth[:k])
            cuts = min_syllable_cuts(active_keys, self.valid_syls, self.valid_inits)
            warm_tail_pos = cuts[-pol.warm_tail_syls - 1] if len(cuts) > pol.warm_tail_syls else 0

        ranked, s_st = search_step(
            self.backend,
            self.sp,
            self.index,
            active_keys,
            context=ctx,
            mode="task",
            end_mode=pol.end_mode,
            cont_id=self.cont_id,
            beam=pol.beam,
            topk=pol.topk,
            warm_prefixes=warm_prefixes,
            warm_tail_pos=warm_tail_pos,
            prefill_ext_override=prefill_ext,
            cont_bias=pol.cont_bias,
            tail_beam=pol.tail_beam,
        )
        stats["prefill_toks"] = s_st["prefill_toks"]
        stats["decode_calls"] = s_st["decode_calls"]
        stats["decode_rows"] = s_st["decode_rows"]

        if not ranked:
            return self.prev_top1 or self.committed_text, stats

        cands = [t for t, _, _ in ranked]
        gsc = [s for _, s, _ in ranked]
        path_map = {t: ids for t, _, ids in ranked}
        if pol.lam == 0.0:
            prior, rtoks = None, 0
        elif pol.rescore_skip_margin > 0.0 and (len(cands) <= 1 or (gsc[0] - gsc[1]) >= pol.rescore_skip_margin):
            prior, rtoks = None, 0
        else:
            rcands = (
                cands[:pol.rescore_top_k]
                if (pol.rescore_top_k > 0 and len(cands) > pol.rescore_top_k)
                else cands
            )
            if hasattr(self.backend, "rescore_candidates"):
                prior, rtoks = self.backend.rescore_candidates(self.sp, ctx, rcands)
            else:
                prior, rtoks = _rescore_candidates(self.backend.model, self.sp, ctx, rcands, self.backend.device)
            if prior is not None and len(rcands) < len(cands):
                cands = rcands
                gsc = gsc[:len(rcands)]
            stats["rescore_called"] = int(prior is not None)
        stats["rescore_toks"] = rtoks

        prev_prefix = self.prev_top1[:-1] if len(self.prev_top1) >= 2 else ""
        reranked = _rank_candidates(
            cands, gsc, prior, pol.lam, pol.hysteresis_eta, prev_prefix, self.committed_text
        )
        best_tail = reranked[0][0]
        self.prev_top1 = self.committed_text + best_tail
        self.prev_tail_paths = [path_map[r[0]] for r in reranked[:6] if r[0] in path_map]

        added_pref_toks = self._try_slide_commit(active_keys, reranked)
        if added_pref_toks > 0:
            stats["prefill_toks"] += added_pref_toks
        stats["committed_chars"] = len(self.committed_text)
        return self.prev_top1, stats


class SnapshotStackDecoder:
    """Wraps TrajectoryDecoder with an O(1) commit-boundary snapshot stack for backspace rollback."""

    def __init__(self, inner: TrajectoryDecoder):
        self.inner = inner
        self.history: list[dict[str, Any]] = []

    def _snap(self, key_len: int) -> dict[str, Any]:
        return {
            "key_len": key_len,
            "committed_text": self.inner.committed_text,
            "committed_key_pos": self.inner.committed_key_pos,
            "ctx_kv_ready": self.inner.ctx_kv_ready,
            "prev_top1": self.inner.prev_top1,
            "prev_tail_paths": copy.deepcopy(self.inner.prev_tail_paths),
        }

    def _restore(self, snap: dict[str, Any]) -> None:
        self.inner.committed_text = snap["committed_text"]
        self.inner.committed_key_pos = snap["committed_key_pos"]
        self.inner.ctx_kv_ready = snap["ctx_kv_ready"]
        self.inner.prev_top1 = snap["prev_top1"]
        self.inner.prev_tail_paths = copy.deepcopy(snap["prev_tail_paths"])

    def step_to(self, keys: str) -> tuple[str, dict[str, int]]:
        shrunk = bool(self.history and len(keys) <= self.history[-1]["key_len"])
        while self.history and self.history[-1]["key_len"] >= len(keys):
            self.history.pop()
        if shrunk:
            if self.history:
                self._restore(self.history[-1])
            else:
                self.inner.committed_text = ""
                self.inner.committed_key_pos = 0
                self.inner.ctx_kv_ready = False
                self.inner.prev_top1 = ""
                self.inner.prev_tail_paths = []
        pred, stats = self.inner.step(keys)
        self.history.append(self._snap(len(keys)))
        return pred, stats


def trajectory_metrics(gold: str, preds: list[str]) -> dict[str, Any]:
    """Compute final accuracy and keystroke stability metrics over a prediction trajectory."""
    final_pred = preds[-1] if preds else ""
    final_hit = int(final_pred == gold)
    transitions = max(0, len(preds) - 1)
    flips_c1 = 0
    flips_c2 = 0
    for t in range(1, len(preds)):
        prev_p, cur_p = preds[t - 1], preds[t]
        if len(prev_p) >= 2 and not cur_p.startswith(prev_p[:-1]):
            flips_c1 += 1
        if len(prev_p) >= 3 and not cur_p.startswith(prev_p[:-2]):
            flips_c2 += 1
    max_len = max((len(p) for p in preds), default=0)
    aba = False
    for j in range(max_len):
        seq = []
        for p in preds:
            if j < len(p):
                ch = p[j]
                if not seq or seq[-1] != ch:
                    seq.append(ch)
        if len(seq) >= 3 and len(set(seq)) < len(seq):
            aba = True
            break
    return {
        "final_pred": final_pred,
        "final_hit": final_hit,
        "transitions": transitions,
        "flips_c1": flips_c1,
        "flips_c2": flips_c2,
        "aba": int(aba),
    }
