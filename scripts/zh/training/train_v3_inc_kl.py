"""Repo-native incremental-stability (inc-kl-r2) and SimPO preference post-trainer for zh-v3.

Continues an rs-p05 zh-v3 checkpoint, strips any training-only MTP head via
export_deployed_state_dict(), and trains the pure deployed graph with:
  - Full 512-row rs-p05 replay (200M-teacher KD on non-reuse stores, CE on error & reuse stores)
  - Cross-keystroke prefix self-distillation KL (t2 detached -> t1 student) with <CONT> token
  - Optional reference-free length-normalized SimPO preference loss on homophone / same-initial
    distractors (--mode simpo_kl)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.benchmarks.zh13_lm_scores import common_prefix  # noqa: E402
from vimeml.deployment.zh_inc_search import (  # noqa: E402
    BOS_ID,
    CONTEXT_LIMIT,
    CTX_ID,
    EOS_ID,
    OUT_ID,
    PY_ID,
    align_chars_to_keys,
    build_char_spellings_map,
    resolve_cont_id,
)
from vimeml.posttraining.zh_readings import ReadingTable  # noqa: E402
from vimeml.training.data import file_sha, resolve_read_path, write_json  # noqa: E402
from vimeml.training.joint_zh13 import SPECIAL  # noqa: E402
from vimeml.training.joint_zh_pinyin import Schedule, distilled_loss  # noqa: E402
from vimeml.training.model_zh200m import GPTZh200mConfig, TinyGPTZh200m  # noqa: E402
from vimeml.training.model_zh_v3 import (  # noqa: E402
    ARCHITECTURE as V3_ARCH,
    FORMAT as V3_FMT,
    ZhV3Config,
    ZhV3Decoder,
)
from vimeml.training.train import atomic_checkpoint, optimizer_for  # noqa: E402

TOK_REL = "artifacts/tokenizers/zh-v13/zh-unigram-12288/tokenizer.model"
TOK_SHA = "68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a"
READINGS_REL = "outputs/zh-readings/dict/vime_pinyin.dict.yaml"
TEACHER_REL = "artifacts/models/tiny-zh200m-12k-pinyin-pt-d1024/final.pt"
DEFAULT_POOL_REL = "outputs/v3-inc-inputs/aligned_pool.pkl"

REPLAY_PRIMARY = (
    "artifacts/training-data/zh-pinyin-v2-12k",
    {"plain": 89, "full": 54, "mixed": 72, "initials": 54, "error": 19},
)
REPLAY_EXTRAS = (
    ("artifacts/training-data/zh-colloq-r1-12k", {"plain": 25, "full": 14, "mixed": 19, "initials": 14, "error": 5}, False),
    ("artifacts/training-data/zh-colloq-r2-12k", {"plain": 13, "full": 9, "mixed": 11, "initials": 9, "error": 3}, False),
    ("artifacts/training-data/zh-colloq-chat2-12k", {"plain": 24, "full": 14, "mixed": 19, "initials": 14, "error": 5}, False),
    ("artifacts/training-data/zh-reuse-base-12k", {"plain": 6, "full": 3, "mixed": 4, "initials": 3}, True),
    ("artifacts/training-data/zh-reuse-colloq-r1-12k", {"plain": 1, "full": 1, "mixed": 1, "initials": 1}, True),
    ("artifacts/training-data/zh-reuse-colloq-r2-12k", {"plain": 1, "full": 0, "mixed": 1, "initials": 0}, True),
    ("artifacts/training-data/zh-reuse-chat2-12k", {"plain": 1, "full": 1, "mixed": 1, "initials": 1}, True),
)

_POOL_STATE: dict = {}


def _pool_worker_init():
    import sentencepiece as spm

    tok_path = resolve_read_path(ROOT / TOK_REL)
    sp = spm.SentencePieceProcessor(model_file=str(tok_path))
    table = ReadingTable(str(ROOT / READINGS_REL))
    char_map, _, _, _ = build_char_spellings_map(table)
    _POOL_STATE["sp"] = sp
    _POOL_STATE["char_map"] = char_map


def _extract_store_chunk(spec: tuple[str, str, int, int]) -> list[tuple]:
    store_rel, kind, limit, seed = spec
    sp = _POOL_STATE["sp"]
    char_map = _POOL_STATE["char_map"]
    d = ROOT / store_rel / kind
    toks = np.memmap(resolve_read_path(d / "train.tokens.bin"), mode="r", dtype="<u2")
    offs = np.fromfile(resolve_read_path(d / "train.offsets.bin"), dtype="<u8")
    fsts = np.fromfile(resolve_read_path(d / "train.first.bin"), dtype="u1")
    n = len(fsts)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(n, size=min(n, limit * 2), replace=False)
    out = []
    for idx in idxs:
        a, b = int(offs[idx]), int(offs[idx + 1])
        first = int(fsts[idx])
        seq = toks[a:b].tolist()
        if len(seq) < 8 or seq[0] != BOS_ID or seq[1] != CTX_ID or seq[-1] != EOS_ID:
            continue
        try:
            py_pos = seq.index(PY_ID)
            out_pos = seq.index(OUT_ID)
        except ValueError:
            continue
        if not (2 <= py_pos < out_pos == first - 1 < len(seq) - 2):
            continue
        ctx_str = sp.decode(seq[2:py_pos])
        keys_str = sp.decode(seq[py_pos + 1:out_pos])
        out_str = sp.decode(seq[out_pos + 1:-1])
        if len(out_str) < 2 or len(keys_str) < 2:
            continue
        ends = align_chars_to_keys(keys_str, out_str, char_map)
        if ends is None or len(ends) != len(out_str):
            continue
        out.append((ctx_str, keys_str, out_str, ends, kind))
        if len(out) >= limit:
            break
    return out


def build_aligned_pool(cache_path: Path, workers: int = 12) -> Path:
    if cache_path.is_file():
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    specs = [
        ("artifacts/training-data/zh-pinyin-v2-12k", "full", 34000, 101),
        ("artifacts/training-data/zh-pinyin-v2-12k", "mixed", 33000, 102),
        ("artifacts/training-data/zh-pinyin-v2-12k", "initials", 33000, 103),
        ("artifacts/training-data/zh-colloq-r1-12k", "full", 14000, 201),
        ("artifacts/training-data/zh-colloq-r1-12k", "mixed", 13000, 202),
        ("artifacts/training-data/zh-colloq-r1-12k", "initials", 13000, 203),
        ("artifacts/training-data/zh-colloq-r2-12k", "full", 7000, 301),
        ("artifacts/training-data/zh-colloq-r2-12k", "mixed", 7000, 302),
        ("artifacts/training-data/zh-colloq-r2-12k", "initials", 6000, 303),
        ("artifacts/training-data/zh-colloq-chat2-12k", "full", 14000, 401),
        ("artifacts/training-data/zh-colloq-chat2-12k", "mixed", 13000, 402),
        ("artifacts/training-data/zh-colloq-chat2-12k", "initials", 13000, 403),
    ]
    t0 = time.monotonic()
    samples = []
    with ProcessPoolExecutor(max_workers=min(workers, len(specs)), initializer=_pool_worker_init) as ex:
        for chunk in ex.map(_extract_store_chunk, specs):
            samples.extend(chunk)
    random.Random(20261221).shuffle(samples)
    tmp = cache_path.with_name(f".{cache_path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(samples, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cache_path)
    print(f"[pool] built {len(samples)} aligned samples in {time.monotonic() - t0:.1f}s -> {cache_path}", flush=True)
    return cache_path


def _cov_chars(ends: list[int], t: int) -> int:
    m = 0
    prev = 0
    for e in ends:
        if prev < t:
            m += 1
        else:
            break
        prev = e
    return max(1, m)


def _encode_task_seq(sp, ctx_str: str, keys_str: str, out_str: str, end_tok: int) -> tuple[list[int], int] | None:
    k_ids = sp.encode(keys_str)
    o_ids = sp.encode(out_str)
    if not k_ids or not o_ids:
        return None
    budget = CONTEXT_LIMIT - len(k_ids) - len(o_ids) - 5
    if budget < 0:
        return None
    c_ids = sp.encode(ctx_str) if ctx_str else []
    if len(c_ids) > budget:
        c_ids = c_ids[-budget:]
    seq = [BOS_ID, CTX_ID] + c_ids + [PY_ID] + k_ids + [OUT_ID] + o_ids + [end_tok]
    first = len(c_ids) + len(k_ids) + 4
    if len(seq) > CONTEXT_LIMIT + 1:
        return None
    return seq, first


def _make_distractor(
    rng: random.Random,
    sp_to_chars: dict[str, list[str]],
    keys: str,
    out: str,
    ends: list[int],
) -> str | None:
    """Replace 1 character with a distinct high-frequency homophone or same-initial char."""
    m = len(out)
    if m < 1 or len(ends) < m:
        return None
    prev = 0
    cands = []
    for i in range(m):
        seg = keys[prev:ends[i]].lstrip("'")
        pool = sp_to_chars.get(seg, [])
        alts = [c for c in pool[:14] if c != out[i]]
        if alts:
            cands.append((i, alts))
        prev = ends[i]
    if not cands:
        return None
    pos, alts = rng.choice(cands)
    rep = rng.choice(alts[:6])
    return out[:pos] + rep + out[pos + 1:]


def _make_distractors_k(
    rng: random.Random,
    sp_to_chars: dict[str, list[str]],
    keys: str,
    out: str,
    ends: list[int],
    k: int = 3,
) -> list[str]:
    """Generate up to `k` distinct homophone / same-initial distractors (1-char and 2-char edits)."""
    m = len(out)
    if m < 1 or len(ends) < m or k <= 0:
        return []
    prev = 0
    cands: list[tuple[int, list[str]]] = []
    for i in range(m):
        seg = keys[prev:ends[i]].lstrip("'")
        pool = sp_to_chars.get(seg, [])
        alts = [c for c in pool[:16] if c != out[i]]
        if alts:
            cands.append((i, alts))
        prev = ends[i]
    if not cands:
        return []
    seen = {out}
    results: list[str] = []
    max_tries = k * 8
    for attempt in range(max_tries):
        if len(results) >= k:
            break
        if len(cands) >= 2 and attempt >= k and rng.random() < 0.35:
            p1, p2 = rng.sample(cands, 2)
            chars = list(out)
            chars[p1[0]] = rng.choice(p1[1][:8])
            chars[p2[0]] = rng.choice(p2[1][:8])
            d = "".join(chars)
        else:
            pos, alts = rng.choice(cands)
            d = out[:pos] + rng.choice(alts[:10]) + out[pos + 1:]
        if d not in seen:
            seen.add(d)
            results.append(d)
    return results


def _collate_lm_seqs(items: list[tuple[list[int], int]], device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate pure LM sequences (seq, common_start) with targets covering seq[common_start:] (no EOS)."""
    max_len = max(len(s) for s, _ in items)
    b = len(items)
    pad = torch.zeros((b, max_len), dtype=torch.long, device=device)
    labels = torch.full((b, max_len - 1), -100, dtype=torch.long, device=device)
    for i, (s, common) in enumerate(items):
        t = torch.tensor(s, dtype=torch.long, device=device)
        pad[i, :len(s)] = t
        labels[i, common - 1:len(s) - 1] = t[common:]
    return pad[:, :-1], labels


def _seq_logprob_sums(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    lf = logits.float()
    valid = labels != -100
    ce = F.cross_entropy(lf.transpose(1, 2), torch.clamp(labels, min=0), reduction="none")
    return -(ce * valid).sum(dim=-1)


def _strip_abs_paths(value):
    if isinstance(value, str):
        for marker in ("artifacts/", "outputs/", "configs/", "runs/"):
            idx = value.find(marker)
            if idx > 0 and value.startswith("/"):
                return value[idx:]
        return Path(value).name if value.startswith("/") else value
    if isinstance(value, dict):
        return {k: _strip_abs_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_abs_paths(v) for v in value]
    return value


def _collate_task_seqs(items: list[tuple[list[int], int]], device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s, _ in items)
    b = len(items)
    pad = torch.zeros((b, max_len), dtype=torch.long, device=device)
    labels = torch.full((b, max_len - 1), -100, dtype=torch.long, device=device)
    for i, (s, first) in enumerate(items):
        t = torch.tensor(s, dtype=torch.long, device=device)
        pad[i, :len(s)] = t
        labels[i, first - 1:len(s) - 1] = t[first:]
    return pad[:, :-1], labels


def simpo_preference_loss(
    pos_logits: torch.Tensor,
    pos_labels: torch.Tensor,
    neg_logits: torch.Tensor,
    neg_labels: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.30,
) -> torch.Tensor:
    """Reference-free length-normalized SimPO preference loss over supervised output tokens."""
    pos_f = pos_logits.float()
    neg_f = neg_logits.float()
    vp = pos_labels != -100
    vn = neg_labels != -100
    pos_lp = F.log_softmax(pos_f, dim=-1).gather(-1, torch.clamp(pos_labels, min=0).unsqueeze(-1)).squeeze(-1)
    neg_lp = F.log_softmax(neg_f, dim=-1).gather(-1, torch.clamp(neg_labels, min=0).unsqueeze(-1)).squeeze(-1)
    pos_avg = (pos_lp * vp).sum(dim=-1) / vp.sum(dim=-1).clamp(min=1)
    neg_avg = (neg_lp * vn).sum(dim=-1) / vn.sum(dim=-1).clamp(min=1)
    return -F.logsigmoid(beta * ((pos_avg - neg_avg) - gamma)).mean()


def cosine_lr(step: int, max_steps: int, warmup: int, peak: float, min_lr: float) -> float:
    if step <= warmup:
        return peak * step / max(1, warmup)
    frac = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * frac))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-arm", required=True)
    ap.add_argument("--source-ckpt", type=Path, required=True)
    ap.add_argument("--mode", choices=("kl", "simpo_kl", "rerank_kl"), default="kl")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pool", type=Path, default=ROOT / DEFAULT_POOL_REL)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--min-lr", type=float, default=3.0e-6)
    ap.add_argument("--batch-inc", type=int, default=128)
    ap.add_argument("--weight-inc", type=float, default=0.15)
    ap.add_argument("--kl-weight", type=float, default=0.50)
    ap.add_argument("--cont-share", type=float, default=0.50)
    ap.add_argument("--simpo-weight", type=float, default=0.20)
    ap.add_argument("--simpo-beta", type=float, default=2.0)
    ap.add_argument("--simpo-gamma", type=float, default=0.30)
    ap.add_argument("--simpo-max-pairs", type=int, default=24)
    ap.add_argument("--rerank-weight", type=float, default=0.25)
    ap.add_argument("--rerank-temp", type=float, default=2.0)
    ap.add_argument("--rerank-lam", type=float, default=1.6)
    ap.add_argument("--rerank-groups", type=int, default=16)
    ap.add_argument("--rerank-cands", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=1000)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / "final.pt"
    if final_ckpt.is_file() and (out_dir / "train_summary.json").is_file():
        print(f"[skip] {args.out_arm} already complete", flush=True)
        return

    import sentencepiece as spm

    tok_path = resolve_read_path(ROOT / TOK_REL)
    tok_sha = file_sha(ROOT / TOK_REL)
    if tok_sha != TOK_SHA:
        raise ValueError(f"Tokenizer SHA mismatch: {tok_sha} != {TOK_SHA}")
    sp = spm.SentencePieceProcessor(model_file=str(tok_path))
    cont_id = resolve_cont_id(sp)
    table = ReadingTable(str(ROOT / READINGS_REL))
    _, sp_to_chars, _, _ = build_char_spellings_map(table)

    if not args.pool.is_file():
        build_aligned_pool(args.pool)
    with open(args.pool, "rb") as fh:
        pool = pickle.load(fh)
    print(f"[{args.out_arm}] loaded aligned_pool={len(pool)} mode={args.mode} cont_id={cont_id}", flush=True)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    device = args.device

    source_sha = file_sha(args.source_ckpt)
    saved = torch.load(args.source_ckpt, map_location="cpu", weights_only=True)
    if saved.get("architecture") != V3_ARCH:
        raise ValueError(f"Expected architecture={V3_ARCH}, got {saved.get('architecture')}")
    raw_model = ZhV3Decoder(ZhV3Config(**saved["model_config"]))
    raw_model.load_state_dict(saved["model"], strict=True)
    dep_state, dep_cfg = raw_model.export_deployed_state_dict()
    del raw_model, saved

    model = ZhV3Decoder(ZhV3Config(**dep_cfg))
    model.load_state_dict(dep_state, strict=True)
    del dep_state
    model.to(device).train()
    print(
        f"[{args.out_arm}] deployed params={model.parameter_count():,} "
        f"kv={model.config.kv_cache_layers} mtp_weight={model.config.mtp_weight}",
        flush=True,
    )

    teacher_path = resolve_read_path(ROOT / TEACHER_REL)
    t200_saved = torch.load(teacher_path, map_location="cpu", weights_only=True)
    teacher_200m = TinyGPTZh200m(GPTZh200mConfig(**t200_saved["model_config"]))
    teacher_200m.load_state_dict(t200_saved["model"], strict=True)
    del t200_saved
    teacher_200m.to(device).eval().requires_grad_(False)

    optimizer = optimizer_for(
        model,
        {"weight_decay": 0.1, "learning_rate": args.lr, "beta1": 0.9, "beta2": 0.95},
        torch.device(device),
    )

    start_step = 1
    last_ckpt = out_dir / "last.pt"
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"]) + 1
        print(f"[{args.out_arm}] resumed from step {start_step - 1}", flush=True)

    extras = [(ROOT / rel, mix) for rel, mix, _ in REPLAY_EXTRAS]
    ce_only_sources = [i for i, (_, _, flag) in enumerate(REPLAY_EXTRAS, 1) if flag]
    schedule = Schedule(ROOT / REPLAY_PRIMARY[0], REPLAY_PRIMARY[1], args.seed, 0.30, extras, ce_only_sources)

    from torch.utils.data import DataLoader

    rem_steps = range(start_step - 1, args.max_steps)
    loader = DataLoader(
        schedule,
        batch_size=None,
        sampler=rem_steps,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
        multiprocessing_context="spawn" if args.num_workers > 0 else None,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    w_inc = args.weight_inc
    w_rep = 1.0 - w_inc
    t0 = time.monotonic()
    ema: dict[str, float] = {}
    mfh = (out_dir / "train_metrics.jsonl").open("a", encoding="utf-8", buffering=1)

    for step, batches in enumerate(loader, start_step):
        lr = cosine_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        st: dict[str, float] = {"lr": lr}

        # 1. Exact rs-p05 full 512-slot replay anchor
        tokens = {k: int((b["labels"] != -100).sum()) for k, b in batches.items()}
        batch_rows = sum(int(b["labels"].shape[0]) for k, b in batches.items() if tokens[k] > 0)
        rep_val = 0.0
        if w_rep > 0 and batch_rows > 0:
            for kind, batch in batches.items():
                if not tokens[kind]:
                    continue
                kw = float(batch["labels"].shape[0]) / batch_rows
                ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                hard = batch.get("hard")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if kind == "error" or (hard is not None and bool(hard.all())):
                        loss_sum = model(ids, labels)["loss_sum"]
                    elif hard is None or not bool(hard.any()):
                        with torch.no_grad():
                            t_logits = teacher_200m(ids)
                        loss_sum, _, _ = distilled_loss(model(ids), t_logits, labels, 0.5, 1.0)
                    else:
                        hard_d = hard.to(device)
                        s_logits = model(ids)
                        with torch.no_grad():
                            t_logits = teacher_200m(ids[~hard_d])
                        kd_sum, _, _ = distilled_loss(s_logits[~hard_d], t_logits, labels[~hard_d], 0.5, 1.0)
                        valid_h = labels[hard_d] != -100
                        ce_sum = F.cross_entropy(s_logits[hard_d][valid_h].float(), labels[hard_d][valid_h], reduction="sum")
                        loss_sum = kd_sum + ce_sum
                ml = loss_sum / tokens[kind]
                (w_rep * kw * ml).backward()
                rep_val += float((ml * kw).detach())
        st["replay"] = rep_val

        # 2. Cross-keystroke prefix self-distillation KL (+ optional SimPO distractors)
        n_pairs = max(1, args.batch_inc // 2)
        t1_seqs, t2_seqs, shared_lens = [], [], []
        neg_seqs, pos_specs = [], []
        rk_task_seqs: list[tuple[list[int], int]] = []
        rk_lm_seqs: list[tuple[list[int], int]] = []
        rk_spans: list[tuple[int, int]] = []
        t2_eos_prob = 0.65 if args.cont_share <= 0.60 else 0.50
        attempts = 0
        while len(t1_seqs) < n_pairs and attempts < n_pairs * 8:
            attempts += 1
            sample = pool[rng.randrange(len(pool))]
            ctx_str, keys_str, out_str, ends, _kind = sample
            m = len(out_str)
            if len(keys_str) < 3 or m < 2:
                continue
            k_start = 0
            p_start = 0
            if m >= 3 and rng.random() < 0.50:
                k_start = rng.randint(1, m - 2)
                p_start = ends[k_start - 1]
                while p_start < len(keys_str) and keys_str[p_start] == "'":
                    p_start += 1
                if p_start >= len(keys_str) - 2:
                    k_start = p_start = 0
            eff_ctx = (ctx_str + out_str[:k_start])[-96:] if k_start > 0 else ctx_str
            eff_keys = keys_str[p_start:]
            eff_out = out_str[k_start:]
            eff_ends = [e - p_start for e in ends[k_start:]]
            en = len(eff_keys)
            if en < 2 or len(eff_out) < 1:
                continue
            t1 = rng.randint(1, en - 1)
            t2 = en if rng.random() < t2_eos_prob else rng.randint(t1 + 1, en)
            k1 = eff_keys[:t1].rstrip("'")
            k2 = eff_keys[:t2].rstrip("'")
            if not k1 or not k2:
                continue
            m1 = _cov_chars(eff_ends, t1)
            m2 = len(eff_out) if t2 == en else _cov_chars(eff_ends, t2)
            o1, o2 = eff_out[:m1], eff_out[:m2]
            end2 = EOS_ID if t2 == en else cont_id
            e1 = _encode_task_seq(sp, eff_ctx, k1, o1, cont_id)
            e2 = _encode_task_seq(sp, eff_ctx, k2, o2, end2)
            if e1 is None or e2 is None:
                continue
            o1_ids = sp.encode(o1)
            o2_ids = sp.encode(o2)
            lcp = 0
            while lcp < len(o1_ids) and lcp < len(o2_ids) and o1_ids[lcp] == o2_ids[lcp]:
                lcp += 1
            if lcp < 1:
                continue
            idx_pair = len(t1_seqs)
            t1_seqs.append((e1[0], e1[1]))
            t2_seqs.append((e2[0], e2[1]))
            shared_lens.append(lcp)

            if args.mode == "simpo_kl" and len(neg_seqs) < args.simpo_max_pairs:
                use_t2 = rng.random() < 0.50
                if use_t2:
                    d_o = _make_distractor(rng, sp_to_chars, k2, o2, eff_ends[:m2])
                    if d_o and d_o != o2:
                        eneg = _encode_task_seq(sp, eff_ctx, k2, d_o, end2)
                        if eneg is not None:
                            neg_seqs.append((eneg[0], eneg[1]))
                            pos_specs.append((2, idx_pair))
                else:
                    d_o = _make_distractor(rng, sp_to_chars, k1, o1, eff_ends[:m1])
                    if d_o and d_o != o1:
                        eneg = _encode_task_seq(sp, eff_ctx, k1, d_o, cont_id)
                        if eneg is not None:
                            neg_seqs.append((eneg[0], eneg[1]))
                            pos_specs.append((1, idx_pair))
            elif args.mode == "rerank_kl" and len(rk_spans) < args.rerank_groups:
                use_t2 = rng.random() < 0.70
                k_rk, o_rk, ends_rk, end_rk = (k2, o2, eff_ends[:m2], end2) if use_t2 else (k1, o1, eff_ends[:m1], cont_id)
                distractors = _make_distractors_k(rng, sp_to_chars, k_rk, o_rk, ends_rk, k=max(1, args.rerank_cands - 1))
                if distractors:
                    cands_rk = [o_rk, *distractors]
                    task_grp = [_encode_task_seq(sp, eff_ctx, k_rk, c, end_rk) for c in cands_rk]
                    if all(x is not None for x in task_grp):
                        ctx_only = [BOS_ID] + (sp.encode(eff_ctx) if eff_ctx else [])
                        lm_raw = [[BOS_ID] + sp.encode(eff_ctx + c) for c in cands_rk]
                        if max(len(s) for s in lm_raw) <= CONTEXT_LIMIT + 1:
                            common = common_prefix([ctx_only, *lm_raw])
                            if 1 <= common < min(len(s) for s in lm_raw):
                                g0 = len(rk_task_seqs)
                                rk_task_seqs.extend(task_grp)  # type: ignore[arg-type]
                                rk_lm_seqs.extend((s, common) for s in lm_raw)
                                rk_spans.append((g0, len(rk_task_seqs)))

        if t1_seqs:
            x1, y1 = _collate_task_seqs(t1_seqs, device)
            x2, y2 = _collate_task_seqs(t2_seqs, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits1 = model(x1)
                logits2 = model(x2)
            l1f, l2f = logits1.float(), logits2.float()
            v1, v2 = y1 != -100, y2 != -100
            ce1 = F.cross_entropy(l1f[v1], y1[v1], reduction="mean")
            ce2 = F.cross_entropy(l2f[v2], y2[v2], reduction="mean")
            ce_pair = 0.5 * (ce1 + ce2)

            b_idx, p1_idx, p2_idx = [], [], []
            for bi, ((_, f1), (_, f2), lcp) in enumerate(zip(t1_seqs, t2_seqs, shared_lens)):
                for j in range(lcp):
                    b_idx.append(bi)
                    p1_idx.append(f1 - 1 + j)
                    p2_idx.append(f2 - 1 + j)
            bt = torch.tensor(b_idx, dtype=torch.long, device=device)
            i1 = torch.tensor(p1_idx, dtype=torch.long, device=device)
            i2 = torch.tensor(p2_idx, dtype=torch.long, device=device)
            log_p1 = F.log_softmax(l1f[bt, i1], dim=-1)
            with torch.no_grad():
                p2_sg = F.softmax(l2f[bt, i2], dim=-1)
            kl_loss = F.kl_div(log_p1, p2_sg, reduction="batchmean")

            total_inc = ce_pair + args.kl_weight * kl_loss
            if args.mode == "simpo_kl" and neg_seqs:
                xn, yn = _collate_task_seqs(neg_seqs, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ln = model(xn)
                # Compute per-item positive log-prob average from logits1 / logits2 aligned with neg_seqs
                lnf = ln.float()
                vn = yn != -100
                neg_lp = F.log_softmax(lnf, dim=-1).gather(-1, torch.clamp(yn, min=0).unsqueeze(-1)).squeeze(-1)
                neg_avg = (neg_lp * vn).sum(dim=-1) / vn.sum(dim=-1).clamp(min=1)
                pos_avgs = []
                lp1_all = F.log_softmax(l1f, dim=-1)
                lp2_all = F.log_softmax(l2f, dim=-1)
                for which, pidx in pos_specs:
                    if which == 1:
                        yp, vp, lp_src = y1[pidx], v1[pidx], lp1_all[pidx]
                    else:
                        yp, vp, lp_src = y2[pidx], v2[pidx], lp2_all[pidx]
                    pos_lp = lp_src.gather(-1, torch.clamp(yp, min=0).unsqueeze(-1)).squeeze(-1)
                    pos_avgs.append((pos_lp * vp).sum() / vp.sum().clamp(min=1))
                pos_avg = torch.stack(pos_avgs)
                simpo_loss = -F.logsigmoid(args.simpo_beta * ((pos_avg - neg_avg) - args.simpo_gamma)).mean()
                total_inc = total_inc + args.simpo_weight * simpo_loss
                st["simpo"] = float(simpo_loss.detach())

            if args.mode == "rerank_kl" and rk_spans:
                xt, yt = _collate_task_seqs(rk_task_seqs, device)
                xl, yl = _collate_lm_seqs(rk_lm_seqs, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        t_gen = _seq_logprob_sums(teacher_200m(xt), yt)
                        t_lm = _seq_logprob_sums(teacher_200m(xl), yl)
                    s_gen = _seq_logprob_sums(model(xt), yt)
                temp = args.rerank_temp
                rk_losses = []
                for g0, g1 in rk_spans:
                    t_joint = t_gen[g0:g1] + args.rerank_lam * t_lm[g0:g1]
                    t_p = F.softmax(t_joint / temp, dim=-1)
                    s_log_p = F.log_softmax(s_gen[g0:g1] / temp, dim=-1)
                    rk_losses.append(F.kl_div(s_log_p, t_p, reduction="sum") * (temp ** 2))
                rk_loss = torch.stack(rk_losses).mean()
                total_inc = total_inc + args.rerank_weight * rk_loss
                st["rk_kl"] = float(rk_loss.detach())

            (w_inc * total_inc).backward()
            st["inc_ce"] = float(ce_pair.detach())
            st["inc_kl"] = float(kl_loss.detach())

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        st["grad_norm"] = gn

        for k, v in st.items():
            ema[k] = v if k not in ema else 0.9 * ema[k] + 0.1 * v

        if step == start_step or step % args.log_every == 0 or step == args.max_steps:
            rec = {"step": step, "elapsed_s": round(time.monotonic() - t0, 1), **st}
            mfh.write(json.dumps(rec) + "\n")
            print(
                f"[{args.out_arm} s{step}/{args.max_steps}] r={ema.get('replay',0):.3f} "
                f"ce={ema.get('inc_ce',0):.3f} kl={ema.get('inc_kl',0):.3f} "
                f"sp={ema.get('simpo',0):.3f} rk={ema.get('rk_kl',0):.3f} gn={ema.get('grad_norm',0):.2f} "
                f"lr={lr:.2e} ({rec['elapsed_s']:.0f}s)",
                flush=True,
            )

        if step % args.save_every == 0 and step < args.max_steps:
            atomic_checkpoint(last_ckpt, {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "step": step,
            })

    mfh.close()
    dep_cfg_final = model.configuration()
    payload = {
        "format": V3_FMT,
        "architecture": V3_ARCH,
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": dep_cfg_final,
        "config": {
            "stage": "zh-pinyin-s1",
            "arm": args.out_arm,
            "architecture": V3_ARCH,
            "model": dep_cfg_final,
        },
        "step": args.max_steps,
        "posttraining": {
            "stage": "zh-pinyin-s1",
            "inc_arm": args.out_arm,
            "inc_mode": args.mode,
            "cont_id": cont_id,
            "inc_config": _strip_abs_paths({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}),
        },
        "signatures": {"inc_source_sha256": source_sha},
        "tokenizer_identity": {"tokenizer_model_sha256": TOK_SHA, "vocab_size": 12288, "special_ids": SPECIAL},
    }
    atomic_checkpoint(final_ckpt, payload)
    if last_ckpt.is_file():
        last_ckpt.unlink()
    write_json(out_dir / "train_summary.json", {
        "arm": args.out_arm,
        "mode": args.mode,
        "max_steps": args.max_steps,
        "lr": args.lr,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "deployed_parameters": model.parameter_count(),
        "kv_cache_layers": model.config.kv_cache_layers,
        "final_ema": {k: round(v, 5) for k, v in ema.items()},
    })
    print(f"[done] {args.out_arm} -> {final_ckpt} ({time.monotonic() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
