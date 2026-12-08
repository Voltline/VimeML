"""Runtime loader, prompt builders, constrained/free beam search, and English decoder for vimeml-multi-v1.

Special token IDs for Arch2Decoder trilingual checkpoints (format ``vimeml_multi_v1_arch2``):
  PAD=0, UNK=1, BOS=2, EOS=3, CTX=4, ZH_PY=5, JA_KANA=6, OUT=7, NL=15.
"""
import collections
import json
import math
from pathlib import Path

import numpy as np
import torch

from vimeml.benchmarks.zh13_lm_scores import common_prefix, load as _zh13_load
from vimeml.deployment import ja_search, zh_search
from vimeml.deployment.zh_torch_backend import ModelBatchBackend

FORMAT = "vimeml_multi_v1_arch2"
ARCHITECTURE = "arch2_decoder"
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
CTX_ID = 4
ZH_PY_ID = 5
JA_KANA_ID = 6
OUT_ID = 7
NL_ID = 15
MULTI_SPECIAL_IDS = {
    "pad": PAD_ID,
    "unk": UNK_ID,
    "bos": BOS_ID,
    "eos": EOS_ID,
    "ctx": CTX_ID,
    "zh_py": ZH_PY_ID,
    "ja_kana": JA_KANA_ID,
    "out": OUT_ID,
    "nl": NL_ID,
}
EN_BANDS = ("zero", "low", "mid", "high")


def configure_fp32(device):
    if str(device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")


def _validate_sp(sp, expected_vocab):
    checks = {
        "pad": (sp.pad_id(), PAD_ID),
        "unk": (sp.unk_id(), UNK_ID),
        "bos": (sp.bos_id(), BOS_ID),
        "eos": (sp.eos_id(), EOS_ID),
        "<CTX>": (sp.piece_to_id("<CTX>"), CTX_ID),
        "<ZH_PY>": (sp.piece_to_id("<ZH_PY>"), ZH_PY_ID),
        "<JA_KANA>": (sp.piece_to_id("<JA_KANA>"), JA_KANA_ID),
        "<OUT>": (sp.piece_to_id("<OUT>"), OUT_ID),
    }
    for name, (got, exp) in checks.items():
        if got != exp:
            raise ValueError(f"Tokenizer ID mismatch for {name}: got {got}, expected {exp}")
    nl = sp.encode("\n")
    if nl != [NL_ID]:
        raise ValueError(f"Tokenizer newline encoding mismatch: got {nl}, expected {[NL_ID]}")
    if int(sp.get_piece_size()) != int(expected_vocab):
        raise ValueError(f"Vocab size mismatch: model={expected_vocab}, sp={sp.get_piece_size()}")


def load_multi(checkpoint, tokenizer, device="cpu"):
    """Load an Arch2Decoder ``vimeml_multi_v1_arch2`` checkpoint in FP32 eval mode."""
    configure_fp32(device)
    model, sp, meta = _zh13_load(checkpoint, tokenizer, device)
    if meta.get("checkpoint_format") != FORMAT:
        raise ValueError(f"Unexpected checkpoint format {meta.get('checkpoint_format')!r} in {checkpoint}")
    _validate_sp(sp, model.config.vocab_size)
    model = model.to(device).float().eval()
    out_meta = {
        **meta,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "vocab_size": int(sp.get_piece_size()),
        "tokenizer_sha256": meta["tokenizer_model_sha256"],
    }
    return model, sp, out_meta


def zh_prompt_ids(sp, keys, context="", limit=512, min_output_room=2):
    """[BOS, CTX] + left-trimmed context[-128:] + [ZH_PY_ID] + keys + [OUT_ID]."""
    ctx = sp.encode(context[-128:]) if context else []
    read = sp.encode(keys)
    max_ctx = max(0, int(limit) - int(min_output_room) - (4 + len(read)))
    if len(ctx) > max_ctx:
        ctx = ctx[-max_ctx:] if max_ctx > 0 else []
    return [BOS_ID, CTX_ID] + ctx + [ZH_PY_ID] + read + [OUT_ID]


def ja_prompt_ids(sp, reading, context="", limit=512, min_output_room=2):
    """[BOS, CTX] + left-trimmed context[-64:] + [JA_KANA_ID] + reading + [OUT_ID]."""
    ctx = sp.encode(context[-64:]) if context else []
    read = sp.encode(reading)
    max_ctx = max(0, int(limit) - int(min_output_room) - (4 + len(read)))
    if len(ctx) > max_ctx:
        ctx = ctx[-max_ctx:] if max_ctx > 0 else []
    return [BOS_ID, CTX_ID] + ctx + [JA_KANA_ID] + read + [OUT_ID]


def _log_softmax_np(logits):
    if hasattr(logits, "detach"):
        return logits.detach().float().log_softmax(-1).cpu().numpy()
    x = np.asarray(logits, dtype=np.float32)
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


def disallowed_output_ids(sp):
    """Disallowed special/control/unknown IDs when generating output text (permits EOS_ID=3 and NL_ID=15)."""
    bad = {i for i in range(16) if i not in (EOS_ID, NL_ID)}
    for tid in range(sp.get_piece_size()):
        if tid != EOS_ID and (sp.is_control(tid) or sp.is_unknown(tid)):
            bad.add(tid)
    return np.array(sorted(bad), dtype=np.int64)


@torch.inference_mode()
def lm_score_candidates(model, sp, context, candidates, device="cpu"):
    """FP32 conditional common-prefix LM log-probability sum using ``BOS_ID=2`` and ``PAD_ID=0``."""
    if not candidates or len(set(candidates)) != len(candidates) or any(not c for c in candidates):
        raise ValueError("Candidates must be distinct nonempty strings")
    max_ctx = int(model.config.context_length)
    context_ids = [BOS_ID, *sp.encode(context)]
    sequences = []
    for cand in candidates:
        content = sp.encode(context + cand)
        if sp.decode(content) != context + cand:
            raise ValueError("Context + candidate failed tokenizer roundtrip")
        seq = [BOS_ID, *content]
        if not 1 <= len(seq) - 1 <= max_ctx:
            raise ValueError("Context + candidate exceeds context_length")
        sequences.append(seq)
    common = common_prefix([context_ids, *sequences])
    if common < 1 or any(len(s) <= common for s in sequences):
        raise ValueError("Candidate has zero scored tokens")
    width = max(len(s) - 1 for s in sequences)
    inputs = torch.full((len(sequences), width), PAD_ID, dtype=torch.long)
    targets = inputs.clone()
    mask = torch.zeros_like(inputs, dtype=torch.bool)
    for row, seq in enumerate(sequences):
        inputs[row, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        targets[row, : len(seq) - 1] = torch.tensor(seq[1:], dtype=torch.long)
        mask[row, common - 1 : len(seq) - 1] = True
    with torch.autocast(torch.device(device).type, enabled=False):
        logits = model(inputs.to(device)).float()
    values = logits.log_softmax(-1).gather(-1, targets.to(device).unsqueeze(-1)).squeeze(-1).cpu()
    scores = [float(values[row][mask[row]].sum()) for row in range(len(sequences))]
    if not all(math.isfinite(v) for v in scores):
        raise ValueError("Non-finite candidate score")
    return {"scores": scores, "boundary_retokenized": any(seq[: len(context_ids)] != context_ids for seq in sequences)}


def lm_scores_safe(model, sp, context, candidates, device="cpu"):
    """Batch LM scores with per-candidate safe fallback (None only for ineligible candidates)."""
    if not candidates:
        return []
    uniq = list(dict.fromkeys(candidates))
    try:
        res = lm_score_candidates(model, sp, context, uniq, device=device)
        by_text = dict(zip(uniq, res["scores"]))
        return [by_text.get(c) for c in candidates]
    except ValueError:
        by_text = {}
        for c in uniq:
            if not c:
                continue
            try:
                by_text[c] = lm_score_candidates(model, sp, context, [c], device=device)["scores"][0]
            except ValueError:
                by_text[c] = None
        return [by_text.get(c) for c in candidates]


@torch.inference_mode()
def _task_scores(model, sp, prompt_fn, reading, context, candidates, device="cpu"):
    if not candidates:
        return []
    max_ctx = int(model.config.context_length)
    sequences, valid_idx, prompt_lens = [], [], []
    for idx, cand in enumerate(candidates):
        if not cand:
            continue
        out_ids = sp.encode(cand)
        if not out_ids or sp.decode(out_ids) != cand or any(t < NL_ID for t in out_ids):
            continue
        out_eos = out_ids + [EOS_ID]
        base = prompt_fn(sp, reading, context, limit=max_ctx + 1, min_output_room=len(out_eos))
        seq = base + out_eos
        if len(seq) - 1 > max_ctx:
            continue
        sequences.append(seq)
        valid_idx.append(idx)
        prompt_lens.append(len(base))
    scores = [None] * len(candidates)
    if not sequences:
        return scores
    width = max(len(s) - 1 for s in sequences)
    inputs = torch.full((len(sequences), width), PAD_ID, dtype=torch.long)
    targets = inputs.clone()
    mask = torch.zeros_like(inputs, dtype=torch.bool)
    for row, (seq, plen) in enumerate(zip(sequences, prompt_lens)):
        inputs[row, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        targets[row, : len(seq) - 1] = torch.tensor(seq[1:], dtype=torch.long)
        mask[row, plen - 1 : len(seq) - 1] = True
    with torch.autocast(torch.device(device).type, enabled=False):
        logits = model(inputs.to(device)).float()
    logp = logits.log_softmax(-1).gather(-1, targets.to(device).unsqueeze(-1)).squeeze(-1).cpu()
    for row, orig_idx in enumerate(valid_idx):
        val = float(logp[row][mask[row]].sum())
        scores[orig_idx] = val if math.isfinite(val) else None
    return scores


def zh_task_scores(model, sp, keys, context, candidates, device="cpu"):
    """FP32 conditional log P(candidate + EOS | zh_prompt_ids)."""
    return _task_scores(model, sp, zh_prompt_ids, keys, context, candidates, device=device)


def ja_task_scores(model, sp, reading, context, candidates, device="cpu"):
    """FP32 conditional log P(candidate + EOS | ja_prompt_ids)."""
    return _task_scores(model, sp, ja_prompt_ids, reading, context, candidates, device=device)


def _best_bucket(chunks, beam):
    values = np.concatenate([c[3] for c in chunks]) if len(chunks) > 1 else chunks[0][3]
    owner = np.repeat(np.arange(len(chunks)), [len(c[2]) for c in chunks])
    start = np.cumsum([0] + [len(c[2]) for c in chunks])
    order = np.argsort(-values, kind="stable")
    kept, seen = [], set()
    for lo in range(0, len(order), 4 * beam):
        for i in order[lo : lo + 4 * beam].tolist():
            c = int(owner[i])
            toks, st, tids, _ = chunks[c]
            tid = int(tids[i - int(start[c])])
            child = toks + (tid,)
            if child not in seen:
                seen.add(child)
                kept.append((child, float(values[i]), st, tid))
                if len(kept) == beam:
                    return kept
    return kept


def _run_bucketed_search(backend, sp, base, reading, ok, max_piece_len, lookup_tids, stats, beam=16, topk=10, limit=512):
    if not ok[0] or len(base) >= limit:
        return []
    n = len(reading)
    room = limit - len(base)
    groups = {}

    def moves_at(pos):
        g = groups.get(pos)
        if g is None:
            g = groups[pos] = []
            for end in range(pos + 1, min(n, pos + max_piece_len) + 1):
                if ok[end]:
                    tids = lookup_tids(reading[pos:end])
                    if tids:
                        g.append((end, tids, np.array(tids, dtype=np.int64)))
        return g

    logits, state = backend.prefill(base)
    root_lp = _log_softmax_np(logits)
    buckets, done = {}, {}

    def finish(toks, score):
        text = sp.decode(list(toks))
        if score > done.get(text, (-math.inf,))[0]:
            done[text] = (score, list(toks))

    def expand(toks, score, lp, st, pos):
        if len(toks) + 1 >= room:
            return
        for end, tids, arr in moves_at(pos):
            buckets.setdefault(end, []).append((toks, st, tids, lp[arr].astype(np.float64) + score))

    if n == 0:
        finish((), float(root_lp[EOS_ID]))
    expand((), 0.0, root_lp, state, 0)
    for pos in range(1, n + 1):
        chunks = buckets.pop(pos, None)
        if not chunks:
            continue
        kept = _best_bucket(chunks, beam)
        out, states = backend.decode([h[3] for h in kept], [h[2] for h in kept])
        lps = _log_softmax_np(out)
        stats.calls += 1
        stats.rows += len(kept)
        stats.buckets.append(len(kept))
        for r, (toks, score, _, _) in enumerate(kept):
            if pos == n:
                finish(toks, score + float(lps[r][EOS_ID]))
            else:
                expand(toks, score, lps[r], states[r], pos)
    return sorted(((t, s, ids) for t, (s, ids) in done.items()), key=lambda x: -x[1])[:topk]


def multi_zh_search(backend, sp, index, keys, context="", beam=16, topk=10, limit=512):
    """Pinyin-constrained bucketed beam search using ``[BOS, CTX] + ctx + [ZH_PY_ID] + keys + [OUT_ID]``."""
    stats = zh_search.SearchStats()
    base = zh_prompt_ids(sp, keys, context, limit=limit, min_output_room=max(2, len(keys) + 2))
    ok = index.reachable(keys)
    ranked = _run_bucketed_search(
        backend,
        sp,
        base,
        keys,
        ok,
        index.max_len,
        lambda sub: list(index.by_spelling.get(sub, ())),
        stats,
        beam=beam,
        topk=topk,
        limit=limit,
    )
    return ranked, stats


def free_search_from_base(backend, sp, base, beam=16, topk=10, max_steps=24, limit=512, disallowed=None):
    """Unconstrained task-mode beam search starting from a prebuilt prompt token list."""
    if len(base) >= limit:
        return [], 0, 0
    room = limit - len(base)
    steps = min(room - 1, int(max_steps))
    if steps < 1:
        return [], 0, 0
    banned = disallowed if disallowed is not None else disallowed_output_ids(sp)

    logits, state = backend.prefill(base)
    root_lp = _log_softmax_np(logits)
    root_lp[banned] = -math.inf

    done = {}
    calls = rows = 0

    def finish(toks, score):
        text = sp.decode(list(toks))
        if text and score > done.get(text, (-math.inf,))[0]:
            done[text] = (score, list(toks))

    order = np.argsort(-root_lp, kind="stable")[: beam + 1]
    active = []
    for tid in order.tolist():
        val = float(root_lp[tid])
        if not math.isfinite(val) or tid == EOS_ID:
            continue
        active.append(((tid,), val, state, tid))
        if len(active) == beam:
            break

    for _ in range(1, steps):
        if not active:
            break
        out, states = backend.decode([h[3] for h in active], [h[2] for h in active])
        lps = _log_softmax_np(out)
        lps[:, banned] = -math.inf
        calls += 1
        rows += len(active)

        candidates = []
        for r, (toks, score, _, _) in enumerate(active):
            row_lp = lps[r]
            eos_val = float(row_lp[EOS_ID])
            if math.isfinite(eos_val):
                finish(toks, score + eos_val)
            row_no_eos = row_lp.copy()
            row_no_eos[EOS_ID] = -math.inf
            top = np.argpartition(-row_no_eos, min(beam, len(row_no_eos) - 1))[:beam]
            top = top[np.argsort(-row_no_eos[top], kind="stable")]
            for tid in top.tolist():
                v = float(row_no_eos[tid])
                if math.isfinite(v):
                    candidates.append((toks + (tid,), score + v, states[r], tid))
        candidates.sort(key=lambda x: -x[1])
        next_active, seen = [], set()
        for cand in candidates:
            if cand[0] not in seen:
                seen.add(cand[0])
                next_active.append(cand)
                if len(next_active) == beam:
                    break
        active = next_active

    ranked = sorted(((t, s, ids) for t, (s, ids) in done.items()), key=lambda x: -x[1])[:topk]
    return ranked, calls, rows


def multi_ja_search(backend, sp, index, reading, context="", beam=16, topk=10, limit=512, fallback_free=True, disallowed=None):
    """Kana-constrained bucketed beam search using ``JA_KANA_ID=6`` with optional free fallback."""
    stats = ja_search.SearchStats(mode="constrained")
    base = ja_prompt_ids(sp, reading, context, limit=limit, min_output_room=max(2, len(reading) + 2))
    ok = index.reachable(reading)
    ranked = _run_bucketed_search(
        backend,
        sp,
        base,
        reading,
        ok,
        index.max_len,
        lambda sub: index.by_reading.get(sub),
        stats,
        beam=beam,
        topk=topk,
        limit=limit,
    )
    if ranked:
        return ranked, stats
    if fallback_free:
        fbase = ja_prompt_ids(sp, reading, context, limit=limit, min_output_room=max(8, len(reading) + 4))
        ranked, calls, rows = free_search_from_base(
            backend,
            sp,
            fbase,
            beam=beam,
            topk=topk,
            max_steps=max(8, len(reading) + 8),
            limit=limit,
            disallowed=disallowed,
        )
        stats.mode = "free"
        stats.fallback = True
        stats.calls += calls
        stats.rows += rows
        return ranked, stats
    return [], stats


class EnglishPieceDecoder:
    """Word-level next-word and prefix beam decoder over SentencePiece vocabulary."""

    def __init__(self, sp, max_cont_steps=6):
        self.sp = sp
        self.vocab_size = int(sp.get_piece_size())
        self.max_cont_steps = int(max_cont_steps)
        self.start_pieces = []
        self.cont_pieces = []
        boundary = np.zeros(self.vocab_size, dtype=bool)
        cont_set = set()

        for tid in range(self.vocab_size):
            piece = sp.id_to_piece(tid)
            if piece == "▁":
                self.start_pieces.append((tid, ""))
            elif piece.startswith("▁") and len(piece) > 1 and piece[1:].isascii() and piece[1:].isalpha():
                self.start_pieces.append((tid, piece[1:]))
            elif tid >= 16 and not sp.is_control(tid) and not sp.is_unknown(tid) and not sp.is_byte(tid):
                if piece.isascii() and piece.isalpha():
                    self.cont_pieces.append((tid, piece))
                    cont_set.add(tid)

        for tid in range(self.vocab_size):
            if tid == EOS_ID:
                boundary[tid] = True
            elif tid >= NL_ID and not sp.is_control(tid) and not sp.is_unknown(tid) and tid not in cont_set:
                boundary[tid] = True

        self.boundary_mask = boundary
        self._start_ids = np.array([t for t, _ in self.start_pieces], dtype=np.int64)
        self._cont_ids = np.array([t for t, _ in self.cont_pieces], dtype=np.int64)
        self._empty_start = [(tid, letters) for tid, letters in self.start_pieces if not letters]
        self._start_by_ch = {}
        for tid, letters in self.start_pieces:
            if letters:
                self._start_by_ch.setdefault(letters[0].lower(), []).append((tid, letters))
        self._cont_by_ch = {}
        for tid, letters in self.cont_pieces:
            if letters:
                self._cont_by_ch.setdefault(letters[0].lower(), []).append((tid, letters))

    @staticmethod
    def _logsumexp_masked(lp, mask):
        vals = lp[mask]
        m = float(vals.max())
        if not math.isfinite(m):
            return 0.0
        return m + float(math.log(np.exp(vals - m).sum()))

    @staticmethod
    def _prefix_compatible(word, prefix):
        wl, pl = word.lower(), prefix.lower()
        return wl.startswith(pl) or pl.startswith(wl)

    def search_from_root(self, backend, root_lp, root_state, prefix="", topk=5, beam=16):
        p_low = (prefix or "").lower()
        active = []
        completed = {}

        def record(word, score, lp):
            if not word:
                return
            wl = word.lower()
            if p_low and not wl.startswith(p_low):
                return
            total = score + self._logsumexp_masked(lp, self.boundary_mask)
            prev = completed.get(wl)
            if prev is None or total > prev[0]:
                completed[wl] = (total, word)

        if not p_low:
            if len(self._start_ids) > 0:
                scores0 = root_lp[self._start_ids]
                k = min(beam, len(scores0))
                top_idx = np.argpartition(-scores0, k - 1)[:k]
                top_idx = top_idx[np.argsort(-scores0[top_idx], kind="stable")]
                for pos in top_idx.tolist():
                    tid, letters = self.start_pieces[pos]
                    val = float(scores0[pos])
                    if math.isfinite(val):
                        active.append((letters, (tid,), root_state, tid, val))
        else:
            cands0 = []
            for tid, letters in self._empty_start + self._start_by_ch.get(p_low[0], []):
                if self._prefix_compatible(letters, p_low):
                    val = float(root_lp[tid])
                    if math.isfinite(val):
                        cands0.append((letters, (tid,), root_state, tid, val))
            cands0.sort(key=lambda x: -x[4])
            active = cands0[:beam]

        for step in range(self.max_cont_steps + 1):
            if not active:
                break
            out, states = backend.decode([a[3] for a in active], [a[2] for a in active])
            lps = _log_softmax_np(out)
            next_cands = []
            for r, (word, toks, _st, _tid, score) in enumerate(active):
                lp = lps[r]
                record(word, score, lp)
                if step == self.max_cont_steps or len(word) >= 20:
                    continue
                if not p_low or word.lower().startswith(p_low):
                    if len(self._cont_ids) > 0:
                        cont_lps = lp[self._cont_ids]
                        k = min(beam, len(cont_lps))
                        if k > 0:
                            top_c = np.argpartition(-cont_lps, k - 1)[:k]
                            top_c = top_c[np.argsort(-cont_lps[top_c], kind="stable")]
                            for idx_c in top_c.tolist():
                                c_tid, c_letters = self.cont_pieces[idx_c]
                                val = float(cont_lps[idx_c])
                                if math.isfinite(val):
                                    next_cands.append((word + c_letters, toks + (c_tid,), states[r], c_tid, score + val))
                elif len(word) < len(p_low):
                    rem_ch = p_low[len(word)]
                    for c_tid, c_letters in self._cont_by_ch.get(rem_ch, ()):
                        nw = word + c_letters
                        if self._prefix_compatible(nw, p_low):
                            val = float(lp[c_tid])
                            if math.isfinite(val):
                                next_cands.append((nw, toks + (c_tid,), states[r], c_tid, score + val))
            next_cands.sort(key=lambda x: -x[4])
            seen, pruned = set(), []
            for cand in next_cands:
                if cand[1] not in seen:
                    seen.add(cand[1])
                    pruned.append(cand)
                    if len(pruned) == beam:
                        break
            active = pruned

        ordered = sorted(completed.values(), key=lambda x: -x[0])
        return [w for _sc, w in ordered[:topk]]


def load_ime_en_split(bench_dir, split="development", confirmation=None):
    """Anti-contamination loader for ``ime-en-v1``: blocks non-development splits without a committed confirmation."""
    if split != "development" and not (
        isinstance(confirmation, dict) and confirmation.get("path") and confirmation.get("commit")
    ):
        raise ValueError(f"refusing to open sealed split {split!r} without confirmation")
    path = Path(bench_dir) / split / "evaluation_items.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _score_en_rows(rows, predict_next_fn, predict_prefix_fn):
    per_item = []
    for row in rows:
        target = row["target"].lower()
        ctx = row["left_context"]
        next_cands = [w.lower() for w in predict_next_fn(ctx, topk=5)]
        p1_cands = [w.lower() for w in predict_prefix_fn(ctx, row["probes"]["p1"], topk=3)]
        p2_cands = [w.lower() for w in predict_prefix_fn(ctx, row["probes"]["p2"], topk=3)]
        p50_cands = [w.lower() for w in predict_prefix_fn(ctx, row["probes"]["p50"], topk=3)]

        needed = len(target)
        if target in next_cands[:1]:
            needed = 0
        else:
            for k in range(1, len(target)):
                pcands = [w.lower() for w in predict_prefix_fn(ctx, target[:k], topk=1)]
                if pcands and pcands[0] == target:
                    needed = k
                    break

        per_item.append({
            "id": row["id"],
            "host": row.get("host") or row["doc_id"],
            "doc_id": row["doc_id"],
            "track": row.get("track"),
            "rule_band": row.get("rule_band"),
            "target_len": len(target),
            "needed_chars": needed,
            "saved_chars": max(0, len(target) - needed),
            "next_top1": target in next_cands[:1],
            "next_top3": target in next_cands[:3],
            "next_top5": target in next_cands[:5],
            "p1_top1": target in p1_cands[:1],
            "p1_top3": target in p1_cands[:3],
            "p2_top1": target in p2_cands[:1],
            "p2_top3": target in p2_cands[:3],
            "p50_top1": target in p50_cands[:1],
            "p50_top3": target in p50_cands[:3],
        })
    return per_item


def _summarize_en_bucket(bucket_rows):
    n = len(bucket_rows)
    if n == 0:
        return {"cases": 0}
    tot_chars = sum(r["target_len"] for r in bucket_rows)
    tot_saved = sum(r["saved_chars"] for r in bucket_rows)
    return {
        "cases": n,
        "clusters": len({r["host"] for r in bucket_rows}),
        "total_chars": tot_chars,
        "saved_chars": tot_saved,
        "next_word_top1": round(100.0 * sum(r["next_top1"] for r in bucket_rows) / n, 2),
        "next_word_top3": round(100.0 * sum(r["next_top3"] for r in bucket_rows) / n, 2),
        "next_word_top5": round(100.0 * sum(r["next_top5"] for r in bucket_rows) / n, 2),
        "prefix": {
            p: {
                "top1": round(100.0 * sum(r[f"{p}_top1"] for r in bucket_rows) / n, 2),
                "top3": round(100.0 * sum(r[f"{p}_top3"] for r in bucket_rows) / n, 2),
            }
            for p in ("p1", "p2", "p50")
        },
        "ksr": round(100.0 * tot_saved / max(1, tot_chars), 2),
    }


def summarize_en_per_item(per_item):
    """Aggregate metrics (overall, by_track, by_band) strictly from sanitized per-item outcomes."""
    out = {
        "overall": _summarize_en_bucket(per_item),
        "by_track": {},
        "by_band": {},
    }
    for track in ("web", "colloq"):
        sub = [r for r in per_item if r.get("track") == track]
        if sub:
            out["by_track"][track] = _summarize_en_bucket(sub)
    for band in EN_BANDS:
        sub = [r for r in per_item if r.get("rule_band") == band]
        if sub:
            out["by_band"][band] = _summarize_en_bucket(sub)
    return out


def evaluate_ime_en(model, sp, bench_dir, device="cpu", split="development", beam=16, confirmation=None):
    """Evaluate ``ime-en-v1`` next-word, prefix completion, and KSR using an existing loaded model."""
    items = load_ime_en_split(bench_dir, split=split, confirmation=confirmation)
    backend = ModelBatchBackend(model, device)
    decoder = EnglishPieceDecoder(sp)
    max_prefill = max(16, int(model.config.context_length) - 16)
    root_cache = collections.OrderedDict()
    pred_cache = {}

    def get_root(ctx):
        if ctx in root_cache:
            root_cache.move_to_end(ctx)
            return root_cache[ctx]
        if len(root_cache) >= 8:
            root_cache.popitem(last=False)
        c_ids = sp.encode(ctx) if ctx else []
        if len(c_ids) > max_prefill - 1:
            c_ids = c_ids[-(max_prefill - 1) :]
        root_lp_t, root_st = backend.prefill([BOS_ID] + c_ids)
        val = (_log_softmax_np(root_lp_t), root_st)
        root_cache[ctx] = val
        return val

    def predict_next(ctx, topk=5):
        key = (ctx, "")
        if key not in pred_cache:
            rlp, rst = get_root(ctx)
            pred_cache[key] = decoder.search_from_root(backend, rlp, rst, prefix="", topk=max(5, int(topk)), beam=beam)
        return pred_cache[key][:topk]

    def predict_prefix(ctx, prefix, topk=3):
        p_low = prefix.lower()
        key = (ctx, p_low)
        if key not in pred_cache:
            rlp, rst = get_root(ctx)
            pred_cache[key] = decoder.search_from_root(backend, rlp, rst, prefix=p_low, topk=max(5, int(topk)), beam=beam)
        return pred_cache[key][:topk]

    per_item = _score_en_rows(items, predict_next, predict_prefix)
    return {"metrics": summarize_en_per_item(per_item), "per_item": per_item}
