"""vimeml-tiny-zh-v1 pretraining arms (docs/zh-CN/zh/training/training-zh-v1-plan.md).

The V4.2 LM/chat recipe on Chinese stores. Each arm has its own frozen mixture
from prepare_zh13.py; the arm fixes vocabulary, layer count, pool, epochs and
seed. Milestone k (k = 1..20) is the first update at or after k/20 of max_steps:
full FP32 web/chat validation and memorization-probe BPC. Checkpoints are kept
at milestones 1 and 4 (1/20 and 1/5 of the budget) and at the end (final.pt).

Joint pinyin pretraining (stage "zh-pinyin-pt", zh three-task arm 3): a [pinyin] section
names a registered arm (plain_arm) whose mixture, seed, schedule and budget are reused
unchanged, plus build_zh_pinyin.py stores. Every update then adds pinyin.mix samples
(step-indexed, joint_zh_pinyin.Schedule) to the arm's lm_batch windows; the loss is
"per_kind": (lm_batch / batch) * mean LM loss + sum_k (mix[k] / batch) * mean loss of k.
Pinyin validation (loss, teacher-forced exact) runs at every milestone and eval_every.

A joint run may set architecture = "tiny_gpt_zh200m" with a 200M shape of the plain arm's
vocabulary and context (12K/L15/c128): same data, seed and schedule, the larger model.
Checkpoints then carry the zh-200m format, so zh-200m loaders read them.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from vimeml.training.data import SentenceWindowDataset, file_sha, write_json
from dataclasses import asdict

from vimeml.training.model_zh13 import SHAPES, GPTZh13Config, TinyGPTZh13
from vimeml.training import model_loop_arch2, model_zh200m, model_zh_v3
from vimeml.training.train import (optimizer_for, learning_rate, atomic_checkpoint, rng_state,
                                   restore_rng, resolve_precision, amp_context)
from vimeml.training.zh13_data import ARMS, training_dataset
from vimeml.posttraining.streams import CommittedStream, loader_for, microbatches
from vimeml.posttraining.train import validate
from vimeml.training.distributed import Context, NullWriter, setup as setup_parallel

ROOT = Path(__file__).resolve().parents[3]
STAGE = "zh-v1.3"
ARCHITECTURE = "tiny_gpt_zh13"
FORMAT = "vimeml_tiny_gpt_zh13"
SPECIAL = {"pad": 0, "unk": 1, "bos": 2, "eos": 3}
MILESTONES = 20
KEEP_MILESTONES = (1, 4)
TASK_CONTRACT = {
    "objective": "single_task_lm_token_normalized",
    "tasks": ["web_lm", "chat_lm"],
    "normalization": "total supervised tokens per update",
    "lm": "ordinary_unmarked_LM_all_valid_targets",
    "ime_validation": "none_in_training; Standard zh development scored after training",
    "context_length": 128,
}


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def milestone_steps(total):
    return [math.ceil(k * total / MILESTONES) for k in range(1, MILESTONES + 1)]


PINYIN_STAGE = "zh-pinyin-pt"
PINYIN_KINDS = ("full", "mixed", "initials", "error")
# architecture -> (config class, model class, checkpoint format)
FAMILIES = {ARCHITECTURE: (GPTZh13Config, TinyGPTZh13, FORMAT),
            model_loop_arch2.ARCHITECTURE: (model_loop_arch2.LoopArch2Config, model_loop_arch2.LoopArch2Decoder,
                                            model_loop_arch2.FORMAT),
            model_zh_v3.ARCHITECTURE: (model_zh_v3.ZhV3Config, model_zh_v3.ZhV3Decoder,
                                       model_zh_v3.FORMAT),
            "tiny_gpt_zh200m": (model_zh200m.GPTZh200mConfig, model_zh200m.TinyGPTZh200m,
                                "vimeml_tiny_gpt_zh200m")}


def family(plan):
    return plan.get("architecture", ARCHITECTURE)


def build_model(config, plan):
    configuration, model, _ = FAMILIES[family(plan)]
    return model(configuration(**config["model"]))


def build_plan(config, root=ROOT, verify_files=True):
    if "pinyin" in config:
        return pinyin_plan(config, root, verify_files)
    root = Path(root)
    arch = config.get("architecture")
    if (config.get("stage") != STAGE or arch not in (ARCHITECTURE, model_loop_arch2.ARCHITECTURE, model_zh_v3.ARCHITECTURE)
            or config.get("initialization") != {"mode": "random"}):
        raise ValueError("vimeml-tiny-zh-v1 requires explicit random initialization; no source checkpoint")
    arm = config.get("arm")
    if arm not in ARMS:
        raise ValueError("Unknown vimeml-tiny-zh-v1 arm")
    vocab, pool, epochs, seed = ARMS[arm]
    s = dict(config["training"])
    if arch == model_loop_arch2.ARCHITECTURE:
        model = model_loop_arch2.LoopArch2Config(**config["model"])
        if (model.vocab_size, model.context_length, s["seed"]) != (vocab, 128, seed):
            raise ValueError(f"{arm} loop configuration differs from its registered arm")
        parameters = model_loop_arch2.parameter_count_for(model)
    elif arch == model_zh_v3.ARCHITECTURE:
        model = model_zh_v3.ZhV3Config(**config["model"])
        if (model.vocab_size, model.context_length, s["seed"]) != (vocab, 128, seed):
            raise ValueError(f"{arm} zh-v3 configuration differs from its registered arm")
        parameters = model_zh_v3.parameter_count_for(model)
    else:
        model = GPTZh13Config(**config["model"])
        if (model.vocab_size, model.n_layers, s["seed"]) != (vocab, SHAPES[vocab][0], seed):
            raise ValueError(f"{arm} configuration differs from its registered arm")
        parameters = SHAPES[vocab][1]
    for key in ("lm_batch", "lm_microbatch", "num_workers", "cpu_threads", "log_every", "eval_every",
                "checkpoint_every", "validation_batch", "bucket_multiplier", "warmup_steps"):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError(f"Invalid training integer: {key}")
    for key in ("smoke_updates", "smoke_validation_windows"):
        if type(s.get(key, 0)) is not int or s.get(key, 0) < 0:
            raise ValueError(f"Invalid smoke setting: {key}")
    smoke = s.get("smoke_updates", 0) > 0
    if s.get("smoke_validation_windows", 0) and not smoke:
        raise ValueError("Validation limits are for smoke runs only")
    if smoke and s["smoke_updates"] < MILESTONES:
        raise ValueError("Smoke runs need at least 20 updates to reach every milestone")
    for key in ("learning_rate", "min_learning_rate", "beta1", "beta2", "weight_decay", "grad_clip"):
        if not math.isfinite(s[key]) or s[key] <= 0:
            raise ValueError(f"Invalid training scalar: {key}")
    compiled = config["runtime"]["compile_backbone"]
    if not ((s["device"] == "cuda" and s["precision"] == "bf16" and compiled)
            or (s["device"] == "cpu" and s["precision"] == "fp32" and not compiled and smoke)):
        raise ValueError("Formal training is CUDA/BF16/compiled; only smoke runs are CPU/FP32")
    if (not 0 < s["min_learning_rate"] <= s["learning_rate"] or s["beta1"] >= 1 or s["beta2"] >= 1
            or s["prefix_crop_probability"] != 0.30 or s["lm_microbatch"] > s["lm_batch"]):
        raise ValueError("vimeml-tiny-zh-v1 optimizer/crop/microbatch contract mismatch")
    mix_dir = root / config["data_mixture"]["directory"]
    mix = read(mix_dir / "manifest.json")
    request = mix["request"]
    if (mix["status"] != "complete" or request["arm"] != arm or request["vocab_size"] != vocab
            or request["pool"] != pool or request["epochs"] != epochs or len(mix["epochs"]) != epochs
            or request["seed"] != seed or request["crop_probability"] != s["prefix_crop_probability"]):
        raise ValueError("Frozen mixture differs from the training configuration")
    if file_sha(mix_dir / "manifest.json") != config["dataset_sha256"]:
        raise ValueError("vimeml-tiny-zh-v1 dataset manifest changed")
    required = {mix_dir / "manifest.json": config["dataset_sha256"],
                mix_dir / "request.json": file_sha(mix_dir / "request.json"),
                mix_dir / mix["probe"]["file"]: mix["probe"]["sha256"]}
    for record in mix["epochs"]:
        required[mix_dir / record["file"]] = record["sha256"]
    for store in (request["web"], request["chat"]):
        folder, index = root / store["token_dir"], root / store["index_dir"]
        manifest, windows = read(folder / "manifest.json"), read(index / "manifest.json")
        if (file_sha(folder / "manifest.json") != store["token_manifest_sha256"]
                or file_sha(index / "manifest.json") != store["window_manifest_sha256"]
                or manifest["tokenizer_model_sha256"] != request["tokenizer_model_sha256"]
                or manifest["vocab_size"] != vocab or manifest["special_ids"] != SPECIAL):
            raise ValueError(f"Changed {store['name']} store or tokenizer")
        for name, digest in manifest["output_sha256"].items():
            required[folder / name] = digest
        for split in ("train", "validation"):
            required[index / f"{split}.windows.npz"] = windows["splits"][split]["index_sha256"]
        required[folder / "manifest.json"] = store["token_manifest_sha256"]
        required[index / "manifest.json"] = store["window_manifest_sha256"]
    code = {p.relative_to(ROOT).as_posix(): file_sha(p) for p in sorted((ROOT / "src/vimeml").rglob("*.py"))}
    code["scripts/zh/training/train_zh13.py"] = file_sha(ROOT / "scripts/zh/training/train_zh13.py")
    signatures = {"dataset": config["dataset_sha256"], "tokens": request["web"]["token_manifest_sha256"],
                  "windows": request["web"]["window_manifest_sha256"],
                  "code": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()}
    if verify_files:
        for path, digest in required.items():
            if file_sha(path) != digest:
                raise ValueError("Changed training dependency: " + str(path))
    s["epochs"] = epochs
    s["updates_per_epoch"] = [math.ceil(r["windows"] / s["lm_batch"]) for r in mix["epochs"]]
    s["windows_per_epoch"] = [r["windows"] for r in mix["epochs"]]
    s["max_steps"] = sum(s["updates_per_epoch"])
    if "budget_fraction" in s:
        truncate(s)
    s["milestone_steps"] = milestone_steps(s["smoke_updates"] if smoke else s["max_steps"])
    web_manifest = read(root / request["web"]["token_dir"] / "manifest.json")
    identity = {"tokenizer_model_sha256": request["tokenizer_model_sha256"], "vocab_size": vocab,
                "special_ids": SPECIAL, "reserved_ids": web_manifest["reserved_ids"]}
    return {"stage": STAGE, "arm": arm, "parameters": parameters, "settings": s, "signatures": signatures,
            **({"architecture": arch} if arch != ARCHITECTURE else {}),
            "code_sha256": code, "tokenizer_identity": identity, "request": request, "probe": mix["probe"],
            "budget": {"web_characters_total": mix["web_characters_total"], "chat_passes": mix["chat_passes"],
                       "effective_tokens": sum(r["effective_tokens"] for r in mix["epochs"])},
            "required_files": {Path(p).resolve().as_posix(): h for p, h in required.items()},
            "task_contract": {**TASK_CONTRACT, **({"architecture": arch} if arch != ARCHITECTURE else {}),
                              "arm": arm, "pool": pool, "epochs": epochs}}


def truncate(s):
    """budget_fraction f in (0, 1): train the first round(f * max_steps) updates of the arm's data order as a
    complete run (the cosine schedule, warmup and milestones span the shortened run). Epochs past the cut are
    dropped and the last one kept ends at the cut."""
    fraction = s["budget_fraction"]
    if type(fraction) is not float or not 0 < fraction < 1:
        raise ValueError("budget_fraction is a float in (0, 1)")
    left = round(fraction * s["max_steps"])
    updates, windows = [], []
    for count, total in zip(s["updates_per_epoch"], s["windows_per_epoch"]):
        if left <= 0:
            break
        take = min(count, left)
        updates.append(take)
        windows.append(total if take == count else take * s["lm_batch"])
        left -= take
    s.update(epochs=len(updates), updates_per_epoch=updates, windows_per_epoch=windows, max_steps=sum(updates))


def pinyin_plan(config, root=ROOT, verify_files=True):
    """The registered plain arm's plan, extended with the pinyin stores and mix."""
    root = Path(root)
    p = config["pinyin"]
    if config.get("stage") != PINYIN_STAGE or config.get("arm") in ARMS:
        raise ValueError("Joint pinyin pretraining needs stage zh-pinyin-pt and its own arm name")
    architecture = config.get("architecture")
    if architecture not in FAMILIES:
        raise ValueError("Joint pinyin pretraining takes the zh13 or zh-200m architecture")
    base = {k: v for k, v in config.items() if k != "pinyin"}
    base.update(stage=STAGE, arm=p["plain_arm"])
    if architecture != ARCHITECTURE:
        # The plain arm's own checks run on its registered 20M shape; the larger model must
        # keep the arm's vocabulary and context, so it reads the same stores and windows.
        vocab = ARMS[p["plain_arm"]][0] if p.get("plain_arm") in ARMS else None
        if vocab is None:
            raise ValueError("Unknown plain arm")
        large = model_zh200m.GPTZh200mConfig(**config["model"])
        if (large.vocab_size, large.context_length) != (vocab, 128):
            raise ValueError("The zh-200m model must keep the plain arm's vocabulary and context 128")
        base.update(architecture=ARCHITECTURE,
                    model=asdict(GPTZh13Config(vocab_size=vocab, n_layers=SHAPES[vocab][0])))
    plan = build_plan(base, root, verify_files)
    if architecture != ARCHITECTURE:
        plan["architecture"] = architecture
        plan["parameters"] = model_zh200m.SHAPES[(large.vocab_size, large.context_length)][1]
    mix = {k: int(p["mix"].get(k, 0)) for k in PINYIN_KINDS}
    if set(p["mix"]) - set(PINYIN_KINDS) or any(v < 0 for v in mix.values()) or not sum(mix.values()):
        raise ValueError("Invalid pinyin mix")
    directory = root / p["directory"]
    manifest = read(directory / "manifest.json")
    if (file_sha(directory / "manifest.json") != p["manifest_sha256"] or manifest.get("format") != "vimeml_zh_pinyin_v1"
            or manifest.get("status") != "complete"
            or manifest["tokenizer_sha256"] != plan["tokenizer_identity"]["tokenizer_model_sha256"]):
        raise ValueError("Pinyin stores changed or do not match the arm tokenizer")
    required = {directory / "manifest.json": p["manifest_sha256"]}
    for split, stores in manifest["stores"].items():
        for kind in PINYIN_KINDS:
            for name, digest in stores[kind]["files"].items():
                required[directory / kind / name] = digest
    if verify_files:
        for path, digest in required.items():
            if file_sha(path) != digest:
                raise ValueError("Changed training dependency: " + str(path))
    s = plan["settings"]
    examples = int(p.get("validation_examples", 4096))
    if examples < 1 or s["lm_batch"] % s["lm_microbatch"]:
        raise ValueError("Joint pinyin pretraining needs lm_microbatch dividing lm_batch and a positive validation size")
    batch = s["lm_batch"] + sum(mix.values())
    train = {k: manifest["stores"]["train"][k]["examples"] for k in PINYIN_KINDS}
    plan["signatures"]["pinyin"] = p["manifest_sha256"]
    plan["required_files"].update({Path(q).resolve().as_posix(): h for q, h in required.items()})
    plan.update(stage=PINYIN_STAGE, arm=config["arm"])
    plan["pinyin"] = {"directory": p["directory"], "mix": mix, "batch": batch, "plain_arm": p["plain_arm"],
                      "weights": {"lm": s["lm_batch"] / batch, **{k: v / batch for k, v in mix.items()}},
                      "train_examples": train, "validation_examples": examples,
                      "passes": {k: s["max_steps"] * mix[k] / train[k] for k in PINYIN_KINDS if mix[k]}}
    plan["task_contract"] = {**plan["task_contract"], "objective": "joint_lm_and_pinyin_per_kind",
                             "tasks": ["web_lm", "chat_lm", *PINYIN_KINDS], "arm": config["arm"],
                             "normalization": "per_kind: batch share times mean loss per task",
                             "pinyin": {"plain_arm": p["plain_arm"], "mix": mix, "manifest_sha256": p["manifest_sha256"]}}
    if architecture != ARCHITECTURE:
        plan["task_contract"]["architecture"] = architecture
    return plan


def split_rows(batch, cap):
    """A collated batch as row slices of at most `cap` rows (input_ids, labels, lengths), in row order."""
    rows = len(batch["lengths"])
    if rows <= cap:
        return [batch]
    return [{k: batch[k][a:a + cap] for k in ("input_ids", "labels", "lengths")} for a in range(0, rows, cap)]


def update_joint(model, optimizer, lm_batch, extra, weights, s, device, precision, ctx=None, net=None):
    """One update over the LM batch plus one batch per pinyin kind, per_kind normalized.

    With data parallelism (ctx, net = the DDP module) each rank runs its share of every
    global batch; the per-kind denominators stay the global supervised-token counts."""
    ctx, net = ctx or Context(), net or model
    batches = {"lm": lm_batch, **extra}
    tokens = {k: int((b["labels"] != -100).sum()) for k, b in batches.items()}
    if tokens["lm"] <= 0:
        raise ValueError("The LM task needs supervised targets")
    optimizer.zero_grad(set_to_none=True)
    positions = int(lm_batch["input_ids"].numel())
    sums = {kind: 0.0 for kind in batches if tokens[kind]}
    work = [(kind, ctx.share(batches[kind]) if ctx.active else batches[kind]) for kind in sums]
    # With lm_microbatch < lm_batch every task's share on this rank runs in pieces of at most the LM share's
    # rows / (lm_batch / lm_microbatch); losses are sums, so the gradient is unchanged. Equal sizes: one piece.
    work = [(kind, batch) for kind, batch in work if batch is not None]
    if s.get("lm_batch", s["lm_microbatch"]) > s["lm_microbatch"]:
        cap = -(-len(work[0][1]["lengths"]) // (s["lm_batch"] // s["lm_microbatch"]))
        work = [(kind, piece) for kind, batch in work for piece in split_rows(batch, cap)]
    for i, (kind, batch) in enumerate(work):
        ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with ctx.no_sync(net, i == len(work) - 1):
            with amp_context(device, precision):
                loss_sum = net(ids, labels)["loss_sum"]
                loss = loss_sum * (weights[kind] * ctx.world / tokens[kind])
            loss.backward()
        sums[kind] += float(loss_sum.detach())
    if ctx.active:
        sums = dict(zip(sums, ctx.sum(list(sums.values()), device)))
    if not all(math.isfinite(v) for v in sums.values()):
        raise FloatingPointError("Non-finite joint training loss")
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"], error_if_nonfinite=True))
    optimizer.step()
    return {"loss": sums["lm"] / tokens["lm"], "supervised_tokens": tokens["lm"],
            "input_tokens": int(lm_batch["lengths"].sum()), "examples": len(lm_batch["lengths"]),
            "padded_positions": positions, "grad_norm": grad_norm,
            "pinyin": {k: {"loss": sums[k] / tokens[k], "supervised_tokens": tokens[k],
                           "examples": len(batches[k]["lengths"])} for k in sums if k != "lm"}}


def initial_state():
    return {"epoch": 0, "epoch_batch": 0, "step": 0, "lm_cursor": {"epoch": 0, "batch": 0, "offset": 0},
            "milestones": [], "training_seconds": 0.,
            "totals": {"lm": {k: 0 for k in ("examples", "input_tokens", "supervised_tokens", "padded_positions")}}}


def consumed_examples(state, plan):
    s = plan["settings"]
    e, b = state["epoch"], state["epoch_batch"]
    total = sum(s["windows_per_epoch"][:e])
    if e < len(s["updates_per_epoch"]) and b:
        total += s["windows_per_epoch"][e] if b == s["updates_per_epoch"][e] else b * s["lm_batch"]
    return total


def due_milestones(step, plan):
    return [k + 1 for k, point in enumerate(plan["settings"]["milestone_steps"]) if point <= step]


def validate_state(state, plan):
    e, b = state["epoch"], state["epoch_batch"]
    updates = plan["settings"]["updates_per_epoch"]
    if not 0 <= e <= len(updates) or b < 0 or (e == len(updates) and b) or (e < len(updates) and b > updates[e]):
        raise ValueError("Invalid committed LM epoch cursor")
    if state["step"] != sum(updates[:e]) + b:
        raise ValueError("Step does not match committed epoch updates")
    if state["totals"]["lm"]["examples"] != consumed_examples(state, plan):
        raise ValueError("LM exposure does not match committed updates")
    if state["lm_cursor"] != {"epoch": e, "batch": b, "offset": 0}:
        raise ValueError("LM stream cursor mismatch")
    done, due = [r["milestone"] for r in state["milestones"]], due_milestones(state["step"], plan)
    # A crash between the committed update and its validation leaves the last one pending.
    if done != due and done != due[:-1]:
        raise ValueError("Invalid completed/pending milestone history")


def progress(state, plan, status="running", latest=None):
    seconds = state["training_seconds"]
    rate = state["step"] / seconds if seconds else None
    return {"status": status, "arm": plan["arm"], "step": state["step"], "max_steps": plan["settings"]["max_steps"],
            "epoch": state["epoch"], "lm_cursor": state["lm_cursor"], "totals": state["totals"],
            "training_seconds": seconds, "latest_update": latest,
            "training_only_eta_seconds": (plan["settings"]["max_steps"] - state["step"]) / rate if rate else None,
            "latest_milestone": state["milestones"][-1] if state["milestones"] else None}


def update_lm(model, optimizer, batches, s, device, precision, ctx=None, net=None):
    """One atomic logical LM update; never average unequal microbatch means.

    With data parallelism (ctx, net = the DDP module) each rank runs its share of the global
    batch; the denominator stays the global supervised-token count."""
    ctx, net = ctx or Context(), net or model
    denominator = sum(int((b["labels"] != -100).sum()) for b in batches)
    if denominator <= 0:
        raise ValueError("The LM task needs supervised targets")
    optimizer.zero_grad(set_to_none=True)
    inputs = sum(int(b["lengths"].sum()) for b in batches)
    examples = sum(len(b["lengths"]) for b in batches)
    if ctx.active:
        batches = [part for part in (ctx.share(b) for b in batches) if part is not None]
    parts = list(microbatches(batches, s["lm_microbatch"]))
    positions = 0
    pieces = []
    for i, batch in enumerate(parts):
        ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with ctx.no_sync(net, i == len(parts) - 1):
            with amp_context(device, precision):
                result = net(ids, labels)
                loss = result["loss_sum"] * (ctx.world / denominator)
            loss.backward()
        pieces.append(result["loss_sum"].detach())
        positions += ids.numel()
    value = float(torch.stack(pieces).sum())
    if ctx.active:
        value, positions = ctx.sum([value, positions], device)
        positions = int(positions)
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite LM training loss")
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"], error_if_nonfinite=True))
    optimizer.step()
    return {"loss": value / denominator, "supervised_tokens": denominator, "input_tokens": inputs,
            "examples": examples, "padded_positions": positions, "grad_norm": grad_norm}


def checkpoint_payload(model, optimizer, state, config, plan, precision, initialization):
    return {"format": FAMILIES[family(plan)][2], "architecture": family(plan), "model": model.state_dict(),
            "model_config": model.configuration(), "optimizer": optimizer.state_dict(),
            "config": config, "signatures": plan["signatures"], "precision": precision,
            "step": state["step"], "epoch": state["epoch"], "training_state": copy.deepcopy(state),
            "tokenizer_identity": plan["tokenizer_identity"],
            "pretraining": {"stage": plan["stage"], "task_contract": plan["task_contract"]},
            "initialization": initialization, "rng": rng_state(),
            "scheduler": {"step": state["step"], "max_steps": plan["settings"]["max_steps"],
                          "warmup_steps": plan["settings"]["warmup_steps"], "name": "cosine"}}


def restore_checkpoint(saved, model, optimizer, config, plan, precision):
    if (saved.get("format") != FAMILIES[family(plan)][2] or saved.get("architecture") != family(plan)
            or saved.get("model_config") != model.configuration()
            or saved.get("pretraining", {}).get("task_contract") != plan["task_contract"]
            or saved.get("tokenizer_identity") != plan["tokenizer_identity"]):
        raise ValueError("Explicit compatible vimeml-tiny-zh-v1 checkpoint required")
    if saved["config"] != config or saved["signatures"] != plan["signatures"] or saved["precision"] != precision:
        raise ValueError("Resume requires identical config, code, data and precision")
    if saved["step"] != saved["training_state"]["step"] or saved["epoch"] != saved["training_state"]["epoch"]:
        raise ValueError("Checkpoint header and committed state disagree")
    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    return copy.deepcopy(saved["training_state"]), saved["rng"], saved["initialization"]


def run(config, resume=False, root=ROOT):
    from torch.utils.tensorboard import SummaryWriter
    from vimeml.posttraining.infer import fp32_evaluation
    root = Path(root)
    ctx = setup_parallel(config["training"]["device"])
    output, log_dir = root / config["output_dir"], root / config["log_dir"]
    if not resume and ((output.exists() and any(output.iterdir())) or (log_dir.exists() and any(log_dir.iterdir()))):
        raise ValueError("A fresh arm requires empty output and log directories")
    ctx.barrier()                       # every rank has seen the empty directories before rank 0 writes
    if ctx.main:
        print("Verifying the frozen arm mixture, token stores and maps...", flush=True)
    plan = build_plan(config, root, verify_files=ctx.main)
    ctx.barrier()

    def put(path, value):
        if ctx.main:
            write_json(path, value)
    s = plan["settings"]
    torch.set_num_threads(s["cpu_threads"])
    random.seed(s["seed"])
    torch.manual_seed(s["seed"])
    device = ctx.device(s["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("A GPU is required for formal training")
    precision = resolve_precision(device, s["precision"])
    torch.set_float32_matmul_precision("high")
    model = build_model(config, plan).to(device)
    optimizer = optimizer_for(model, s, device)
    state = initial_state()
    initialization = {"mode": "random", "seed": s["seed"], "source_checkpoint": None, "optimizer": "fresh_AdamW"}
    restored = None
    if resume:
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        state, restored, initialization = restore_checkpoint(saved, model, optimizer, config, plan, precision)
        validate_state(state, plan)
        del saved
        if state["epoch"] == s["epochs"] and len(state["milestones"]) == MILESTONES:
            print("Arm is already complete", flush=True)
            return progress(state, plan, "complete")
    if ctx.main:
        output.mkdir(parents=True, exist_ok=True)
    put(output / "config.json", config)
    put(output / "plan.json", plan)
    if config["runtime"]["compile_backbone"]:
        from vimeml.training.runtime_v2 import compile_backbone
        compilation = compile_backbone(model)
    else:
        compilation = None
    net = ctx.wrap(model, device)
    environment = {"data_parallel_ranks": ctx.world, "torch": str(torch.__version__), "cuda": torch.version.cuda, "device": str(device),
                   "precision": precision, "parameters": model.parameter_count(), "initialization": initialization,
                   "compilation": compilation, "validation_precision": "primitive_FP32",
                   "smoke_updates": s.get("smoke_updates", 0)}
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(device)
    put(output / "environment.json", environment)
    request = plan["request"]
    lm_train = training_dataset(root / config["data_mixture"]["directory"], root)
    web, chat = request["web"], request["chat"]
    web_val = SentenceWindowDataset(root / web["token_dir"], root / web["index_dir"], "validation")
    chat_val = SentenceWindowDataset(root / chat["token_dir"], root / chat["index_dir"], "validation")
    web_train = SentenceWindowDataset(root / web["token_dir"], root / web["index_dir"], "train")
    probe_ids = np.load(root / config["data_mixture"]["directory"] / plan["probe"]["file"], allow_pickle=False)
    options = {"workers": s["num_workers"], "multiplier": s["bucket_multiplier"], "pin_memory": device.type == "cuda"}
    lm_loader = loader_for(lm_train, s["lm_batch"], seed=s["seed"], **options)
    limit = s.get("smoke_validation_windows", 0)
    joint = plan.get("pinyin")
    pinyin_stream = pinyin_sets = None
    if joint:
        from torch.utils.data import DataLoader
        from vimeml.training import joint_zh_pinyin as JP
        state["totals"].setdefault("pinyin", {k: {"examples": 0, "supervised_tokens": 0, "loss_sum": 0.0}
                                              for k in joint["mix"] if joint["mix"][k]})
        pinyin_dir = root / joint["directory"]
        schedule = JP.Schedule(pinyin_dir, {"plain": 0, **joint["mix"]}, s["seed"], s["prefix_crop_probability"])
        end = s.get("smoke_updates", 0) or s["max_steps"]
        extra = {"num_workers": s["num_workers"], "pin_memory": device.type == "cuda"}
        if s["num_workers"]:
            extra.update(multiprocessing_context="spawn", prefetch_factor=4, persistent_workers=True)
        pinyin_stream = iter(DataLoader(schedule, batch_size=None, sampler=range(state["step"], end), **extra))
        pinyin_sets = {}
        for kind in PINYIN_KINDS:
            store = JP.Store(pinyin_dir / kind, "validation")
            count = min(len(store), joint["validation_examples"])
            chosen = np.random.default_rng([s["seed"], 11, PINYIN_KINDS.index(kind)]).choice(len(store), count, replace=False)
            pinyin_sets[kind] = (store, sorted(int(i) for i in chosen))

    def pinyin_validation(step, tag):
        with fp32_evaluation(model):
            report = JP.evaluate(model, pinyin_sets, s["validation_batch"], device, limit)
        for kind, r in report.items():
            writer.add_scalar(f"{kind}/{tag}_loss", r["loss"], step)
            writer.add_scalar(f"{kind}/{tag}_tf_exact", r["tf_exact"], step)
        print(f"[pinyin {tag} step {step}] " + " ".join(
            f"{k}={r['loss']:.4f}/{r['tf_exact']:.3f}" for k, r in report.items()), flush=True)
        return report

    def val_loader(data, indices=None):
        if limit:
            indices = list(range(len(data)))[:limit] if indices is None else list(indices[:limit])
        return loader_for(data, s["validation_batch"], workers=0, seed=s["seed"], shuffle=False,
                          indices=indices, pin_memory=device.type == "cuda")
    web_stats = read(root / web["token_dir"] / "manifest.json")["splits"]["validation"]
    chat_stats = read(root / chat["token_dir"] / "manifest.json")["splits"]["validation"]
    full = {"web": (val_loader(web_val), web_stats["prediction_pairs"], web_stats["characters"]),
            "chat": (val_loader(chat_val), chat_stats["prediction_pairs"], chat_stats["characters"]),
            "probe": (val_loader(web_train, [int(i) for i in probe_ids]), plan["probe"]["prediction_pairs"],
                      plan["probe"]["characters"])}
    subset = sorted(random.Random(s["seed"] + 1000019).sample(range(len(web_val)), min(4096, len(web_val))))
    subset_loader = loader_for(web_val, s["validation_batch"], workers=0, seed=s["seed"], indices=subset,
                               shuffle=False, pin_memory=device.type == "cuda")
    if ctx.main:
        writer = SummaryWriter(str(log_dir), purge_step=state["step"] + 1 if resume else None, flush_secs=5)
        metrics = (output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)
    else:
        writer, metrics = NullWriter(), open(os.devnull, "w", encoding="utf-8")
    requested = False
    handlers = {}

    def request_stop(signum, frame):
        nonlocal requested
        if requested:
            raise KeyboardInterrupt("Second interrupt; keep last committed checkpoint")
        requested = True
        print("Saving after the current committed update/validation", flush=True)
    for sig in (signal.SIGINT, signal.SIGTERM):
        handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, request_stop)

    def save(name="last"):
        if not ctx.main:
            return
        payload = checkpoint_payload(model, optimizer, state, config, plan, precision, initialization)
        payload["training_regime"] = "random_initialized_zh_lm_chat_pretraining"
        atomic_checkpoint(output / f"{name}.pt", payload)

    def milestone(k):
        save()
        put(output / "progress.json", progress(state, plan, "validating"))
        report = measure(k) if ctx.main else None
        report = ctx.broadcast(report)
        state["milestones"].append(report)
        if not ctx.main:
            return
        write_json(output / "milestones.json", state["milestones"])
        for name in full:
            value = report[name].get("bpc", report[name]["loss"])
            writer.add_scalar(f"{name}/full_validation_{'bpc' if 'bpc' in report[name] else 'loss'}",
                              value, state["step"])
        if k in KEEP_MILESTONES:
            save(f"milestone-{k:02d}")
        save()
        print(f"[milestone {k}] " + " ".join(f"{n}={report[n].get('bpc', report[n]['loss']):.6f}" for n in full),
              flush=True)

    def measure(k):
        print(f"[milestone {k}/{MILESTONES}] full web, chat and probe validation", flush=True)
        before = rng_state()
        report = {"milestone": k, "step": state["step"], "epoch_position": state["epoch"] + (
            state["epoch_batch"] / s["updates_per_epoch"][state["epoch"]] if state["epoch"] < s["epochs"] else 0),
            "supervised_tokens": state["totals"]["lm"]["supervised_tokens"]}
        with fp32_evaluation(model):
            for name, (loader, pairs, characters) in full.items():
                if limit:
                    report[name] = validate(model, loader, device)
                else:
                    report[name] = validate(model, loader, device, pairs, characters)
        if joint:
            report["pinyin"] = pinyin_validation(state["step"], "milestone")
        restore_rng(before)
        return report

    def pending():
        for k in due_milestones(state["step"], plan):
            if k > len(state["milestones"]):
                milestone(k)
    if restored is not None:
        restore_rng(restored)
    put(output / "progress.json", progress(state, plan, "running" if resume else "initializing"))
    smoke = s.get("smoke_updates", 0)
    try:
        if not resume:
            save()
        pending()
        while state["epoch"] < s["epochs"] and not requested:
            e = state["epoch"]
            lm_stream = CommittedStream(lm_loader, state["lm_cursor"])
            updates = s["updates_per_epoch"][e]
            model.train()
            while state["epoch_batch"] < updates and not requested:
                began = time.perf_counter()
                lm_batch = lm_stream.next_batch()
                rate = learning_rate(state["step"] + 1, s)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                if joint:
                    result = update_joint(model, optimizer, lm_batch, next(pinyin_stream), joint["weights"], s,
                                          device, precision, ctx, net)
                    for kind, r in result.pop("pinyin").items():
                        totals = state["totals"]["pinyin"][kind]
                        totals["examples"] += r["examples"]
                        totals["supervised_tokens"] += r["supervised_tokens"]
                        totals["loss_sum"] += r["loss"] * r["supervised_tokens"]
                        if (state["step"] + 1) % s["log_every"] == 0:
                            writer.add_scalar(f"{kind}/train_loss", r["loss"], state["step"] + 1)
                else:
                    result = update_lm(model, optimizer, [lm_batch], s, device, precision, ctx, net)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                state["step"] += 1
                state["epoch_batch"] += 1
                state["lm_cursor"] = lm_stream.state_dict()
                seconds = time.perf_counter() - began
                state["training_seconds"] += seconds
                requested = ctx.any(requested, device)      # every rank stops after the same update
                for field in state["totals"]["lm"]:
                    state["totals"]["lm"][field] += result[field]
                if state["step"] % s["log_every"] == 0 and ctx.main:
                    latest = {"step": state["step"], "learning_rate": rate, "seconds": seconds, **result}
                    metrics.write(json.dumps(latest) + "\n")
                    writer.add_scalar("lm/train_loss", result["loss"], state["step"])
                    writer.add_scalar("lm/supervised_tokens", state["totals"]["lm"]["supervised_tokens"], state["step"])
                    writer.add_scalar("optimizer/learning_rate", rate, state["step"])
                    writer.add_scalar("optimizer/grad_norm", result["grad_norm"], state["step"])
                    put(output / "progress.json", progress(state, plan, latest=latest))
                    print(f"step={state['step']}/{s['max_steps']} epoch={e + 1}/{s['epochs']} "
                          f"lm={result['loss']:.4f} seconds={seconds:.3f}", flush=True)
                if state["step"] % s["checkpoint_every"] == 0:
                    save()
                if state["step"] % s["eval_every"] == 0 and ctx.main:
                    with fp32_evaluation(model):
                        subset_result = validate(model, subset_loader, device)
                    writer.add_scalar("web/fixed_subset_loss", subset_result["loss"], state["step"])
                    if joint:
                        before = rng_state()
                        subset_result["pinyin"] = pinyin_validation(state["step"], "validation")
                        restore_rng(before)
                    put(output / "subset-validation.json", {"step": state["step"], **subset_result})
                pending()
                net.train()
                if smoke and state["step"] >= smoke:
                    break
            if (smoke and state["step"] >= smoke) or requested:
                break
            state["epoch"] += 1
            state["epoch_batch"] = 0
            state["lm_cursor"] = {"epoch": state["epoch"], "batch": 0, "offset": 0}
            validate_state(state, plan)
            save()
        if smoke and state["step"] >= smoke:
            terminal = "smoke_complete"
        else:
            terminal = "complete" if state["epoch"] == s["epochs"] else "interrupted"
        if terminal == "complete" and len(state["milestones"]) != MILESTONES:
            raise ValueError("Training ended without all 20 milestones")
        save()
        if terminal in ("complete", "smoke_complete"):
            save("final")
        result = progress(state, plan, terminal)
        result["milestones"] = state["milestones"]
        result["checkpoints"] = sorted(p.name for p in output.glob("*.pt"))
        if device.type == "cuda":
            result["peak_allocated_MiB"] = torch.cuda.max_memory_allocated(device) / 2**20
            result["peak_reserved_MiB"] = torch.cuda.max_memory_reserved(device) / 2**20
        put(output / "summary.json", result)
        put(output / "progress.json", result)
        return result
    except BaseException as error:
        put(output / "failure.json", {"status": "failed", "active": True, "error_type": type(error).__name__,
                                              "error": str(error), "last_committed_in_memory_step": state["step"],
                                              "safe_resume_checkpoint": str(output / "last.pt")})
        raise
    finally:
        writer.close()
        metrics.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        lm_train.close()
        ctx.close()
        for data in (web_val, chat_val, web_train):
            data.close()
