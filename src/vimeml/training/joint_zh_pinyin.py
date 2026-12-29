"""Stage 1 of the zh three-task model: continue the 12K 20M on pinyin-conditioned data.

Starts from a finished vimeml-tiny-zh-v1 checkpoint (weights only, fresh AdamW) and trains
on the five stores of build_zh_pinyin.py. Every update takes a fixed number of samples
from each store (data.mix, e.g. plain 256 / full 77 / mixed 77 / initials 77 / error 25).
Store k reads position p = step * mix[k] + j of an endless stream made of seeded
permutations, one per pass, so the batch of any step is a pure function of (seed, step)
and resuming needs nothing but the step.

Optional [[data.extra]] directories (same builder format and tokenizer, e.g. the export-r2
stores) add their own per-kind counts: an extra store reads its own stream (permutation seed
[seed, kind, epoch, 1 + its index]) and its samples join the same kind's batch after the
primary directory's, so normalization sees one batch per kind and data.mix plus every extra
mix is the update. Without extras every batch is byte-identical to before. Validation reads
each kind from the primary directory, or, for a kind the primary lacks (typo), from the first
extra directory that holds it; an extra with an all-zero mix is validation-only.

Kinds: plain, full, mixed, initials, error from build_zh_pinyin.py, and typo (keyboard typos,
data-zh-pinyin-typo.toml), which only an extra directory provides. A kind with a mix must exist
in its directory. Appending typo kept every existing kind's permutation seed and batch order.

plain windows keep the original 0.30 prefix crop (first windows only, at least 8 tokens
left) and supervise every target; pinyin samples supervise output + EOS only.
normalization "tokens": loss = sum of token losses / supervised tokens in the update
(every token equal, plain dominates); "per_kind": sum_k (mix[k] / batch) * mean loss of k.

Distillation (optional [distillation] section): a frozen teacher with the same 12K tokenizer (the
joint-pinyin 200M) runs on the same batch in BF16 without gradients. On every supervised position the
student's loss is (1 - alpha) * cross-entropy on the label + alpha * T^2 * KL(teacher_T || student_T)
with both distributions at temperature T; normalization is the same as without distillation.
distillation.ce_only_kinds (e.g. ["typo"], which the teacher never saw) train on cross-entropy
alone and never run the teacher. An extra directory with ce_only = true (the c10-hard arm of the colloquial
post-training) trains its own rows on cross-entropy alone: those rows carry a per-row `hard` flag in the
collated batch, the teacher still runs on the whole kind batch (same shapes) and only the other rows get the
distilled loss; normalization is unchanged. Without ce_only sources batches carry no `hard` field. The teacher's validation losses are written once, at the start, to teacher_validation.json.

Validation (FP32) at step 0 and every eval_every: loss per store, and for pinyin stores
tf_exact = share of samples whose every output token (and EOS) is the argmax under
teacher forcing. Checkpoints: last.pt every checkpoint_every, a weights-only
step-XXXXXX.pt every keep_every, final.pt at the end.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

from vimeml.training.data import file_sha, resolve_read_path, write_json
from vimeml.training.joint_zh13 import SPECIAL
from vimeml.training import model_loop_arch2, model_zh_v3
from vimeml.training.model_zh13 import SHAPES, GPTZh13Config, TinyGPTZh13
from vimeml.training.train import optimizer_for, learning_rate, atomic_checkpoint, resolve_precision, amp_context
from vimeml.posttraining.streams import TaskCollator

ROOT = Path(__file__).resolve().parents[3]
STAGE = "zh-pinyin-s1"
ARCHITECTURE = "tiny_gpt_zh13"
FORMAT = "vimeml_tiny_gpt_zh13"
FAMILIES = {
    ARCHITECTURE: (GPTZh13Config, TinyGPTZh13, FORMAT),
    model_loop_arch2.ARCHITECTURE: (
        model_loop_arch2.LoopArch2Config,
        model_loop_arch2.LoopArch2Decoder,
        model_loop_arch2.FORMAT,
    ),
    model_zh_v3.ARCHITECTURE: (
        model_zh_v3.ZhV3Config,
        model_zh_v3.ZhV3Decoder,
        model_zh_v3.FORMAT,
    ),
}
DATA_FORMAT = "vimeml_zh_pinyin_v1"
STORES = ("plain", "full", "mixed", "initials", "error", "typo")
BASE_STORES = STORES[:5]          # always in a plan's mix; typo only when a mix names it


def counts(raw):
    return {k: int(raw.get(k, 0)) for k in STORES if k in BASE_STORES or k in raw}
CROP_MINIMUM = 8
SOURCE_FILES = ("src/vimeml/training/joint_zh_pinyin.py", "src/vimeml/training/model_zh13.py",
                "src/vimeml/training/model_v2.py", "src/vimeml/training/train.py",
                "src/vimeml/training/runtime_v2.py", "src/vimeml/posttraining/streams.py",
                "scripts/zh/training/train_zh_pinyin.py", "src/vimeml/training/model_zh200m.py",
                "src/vimeml/training/model_zh800m.py", "src/vimeml/training/model_zh800m_arch2.py",
                "src/vimeml/training/model_loop_arch2.py", "src/vimeml/training/model_zh_v3.py",
                "src/vimeml/training/zh_desktop.py")


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


class Store:
    def __init__(self, directory, split):
        self.directory, self.split = Path(directory), split
        tok_path = resolve_read_path(self.directory / f"{split}.tokens.bin")
        off_path = resolve_read_path(self.directory / f"{split}.offsets.bin")
        fst_path = resolve_read_path(self.directory / f"{split}.first.bin")
        self.ids = np.memmap(tok_path, mode="r", dtype="<u2")
        if os.environ.get("VIMEML_STAGE_DIR"):
            self.offsets = np.memmap(off_path, mode="r", dtype="<u8")
            self.first = np.memmap(fst_path, mode="r", dtype="u1")
        else:
            self.offsets = np.fromfile(off_path, dtype="<u8")
            self.first = np.fromfile(fst_path, dtype="u1")
        if len(self.offsets) != len(self.first) + 1 or int(self.offsets[-1]) != len(self.ids):
            raise ValueError(f"{directory}/{split} storage size mismatch")

    def __len__(self):
        return len(self.first)

    def get(self, index):
        return self.ids[int(self.offsets[index]):int(self.offsets[index + 1])].tolist(), int(self.first[index])


def shifted(ids, first, crop=0):
    """first == 1: LM window (every target); otherwise output + EOS only."""
    if first == 1:
        ids = ids[crop:]
        return {"input_ids": ids[:-1], "labels": ids[1:]}
    return {"input_ids": ids[:-1], "labels": [-100] * (first - 1) + ids[first:]}


class Schedule:
    """dataset[step] -> {store: collated batch}; picklable for spawn workers.

    extra: [(directory, mix), ...], read after the primary directory as sources 1, 2, ...
    ce_only_sources: source indices whose rows train on cross-entropy alone; when non-empty every collated
    batch gets a bool `hard` tensor (one per row), otherwise batches are unchanged."""

    def __init__(self, directory, mix, seed, crop_probability, extra=(), ce_only_sources=()):
        self.directory, self.mix, self.seed, self.crop_probability = Path(directory), dict(mix), seed, crop_probability
        self.extra = [(Path(d), dict(m)) for d, m in extra]
        self.ce_only_sources = sorted(set(ce_only_sources))
        self._open()

    def _open(self):
        sources = [(self.directory, self.mix)] + self.extra
        self.sources = [(i, kind, Store(d / kind, "train"), m[kind])
                        for kind in STORES for i, (d, m) in enumerate(sources) if m.get(kind, 0)]
        self.stores = {(i, kind): store for i, kind, store, _ in self.sources}
        self.cache = {}
        self.collate = TaskCollator(128)

    def __getstate__(self):
        return {"directory": self.directory, "mix": self.mix, "seed": self.seed,
                "crop_probability": self.crop_probability, "extra": self.extra,
                "ce_only_sources": self.ce_only_sources}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.extra = state.get("extra", [])
        self.ce_only_sources = state.get("ce_only_sources", [])
        self._open()

    def permutation(self, kind, epoch, source=0):
        key = (source, kind, epoch)
        if key not in self.cache:
            self.cache = {k: v for k, v in self.cache.items() if k[:2] != (source, kind)}
            n = len(self.stores[source, kind])
            seed = [self.seed, STORES.index(kind), epoch] + ([source] if source else [])
            self.cache[key] = np.random.default_rng(seed).permutation(n)
        return self.cache[key]

    def indices(self, kind, step, source=0):
        n = len(self.stores[source, kind])
        count = (self.mix if source == 0 else self.extra[source - 1][1])[kind]
        out = []
        for p in range(step * count, (step + 1) * count):
            out.append(int(self.permutation(kind, p // n, source)[p % n]))
        return out

    def __len__(self):
        return 1 << 40

    def __getitem__(self, step):
        rng = np.random.default_rng([self.seed, 1 << 20, step])
        samples, hard = {}, {}
        for source, kind, store, _ in self.sources:
            for index in self.indices(kind, step, source):
                ids, first = store.get(index)
                crop = 0
                if (first == 1 and ids[0] == 2 and len(ids) - 1 - CROP_MINIMUM >= 1
                        and rng.random() < self.crop_probability):
                    crop = 1 + int(rng.integers(len(ids) - 1 - CROP_MINIMUM))
                samples.setdefault(kind, []).append(shifted(ids, first, crop))
                hard.setdefault(kind, []).append(source in self.ce_only_sources)
        out = {kind: self.collate(group) for kind, group in samples.items()}
        if self.ce_only_sources:
            for kind, batch in out.items():
                batch["hard"] = torch.tensor(hard[kind], dtype=torch.bool)
        return out

    def epochs(self, step):
        return {(kind if source == 0 else f"{kind}@{source}"): step * count / len(store)
                for source, kind, store, count in self.sources}


def build_plan(config, root=ROOT, verify_files=True):
    root = Path(root)
    arch = config.get("architecture")
    if config.get("stage") != STAGE or arch not in FAMILIES:
        raise ValueError("Not a zh-pinyin-s1 configuration")
    model = FAMILIES[arch][0](**config["model"])
    if model.vocab_size != 12288:
        raise ValueError("Stage 1 continues the 12K model")
    s = dict(config["training"])
    for key in ("max_steps", "warmup_steps", "num_workers", "cpu_threads", "log_every", "eval_every",
                "checkpoint_every", "keep_every", "validation_batch", "validation_plain_examples"):
        if type(s[key]) is not int or s[key] < (0 if key == "warmup_steps" else 1):
            raise ValueError(f"Invalid training integer: {key}")
    if s["normalization"] not in ("tokens", "per_kind"):
        raise ValueError("normalization is tokens or per_kind")
    smoke = s.get("smoke_updates", 0) > 0
    compiled = config["runtime"]["compile_backbone"]
    if not ((s["device"] == "cuda" and s["precision"] == "bf16" and compiled)
            or (s["device"] == "cpu" and s["precision"] == "fp32" and not compiled and smoke)):
        raise ValueError("Formal training is CUDA/BF16/compiled; only smoke runs are CPU/FP32")
    if not 0 < s["min_learning_rate"] <= s["learning_rate"]:
        raise ValueError("Invalid learning rates")
    mix = counts(config["data"]["mix"])
    if any(v < 0 for v in mix.values()) or not sum(mix.values()):
        raise ValueError("Invalid mix")
    init = config["initialization"]
    if init.get("mode") != "checkpoint":
        raise ValueError("Stage 1 starts from a checkpoint")
    data_dir = root / config["data"]["directory"]
    manifest = read(data_dir / "manifest.json")
    if manifest.get("format") != DATA_FORMAT or manifest.get("status") != "complete":
        raise ValueError("Incomplete or unsupported pinyin data")
    required = {data_dir / "manifest.json": config["data"]["manifest_sha256"],
                root / init["checkpoint"]: init["checkpoint_sha256"]}
    for split, stores in manifest["stores"].items():
        for kind, record in stores.items():
            for name, digest in record["files"].items():
                required[data_dir / kind / name] = digest
    if file_sha(data_dir / "manifest.json") != config["data"]["manifest_sha256"]:
        raise ValueError("Pinyin data manifest changed")
    if set(config["data"]["mix"]) - set(STORES):
        raise ValueError("Unknown kind in data.mix")
    held = set(manifest["stores"]["train"])
    if any(v and k not in held for k, v in mix.items()):
        raise ValueError("data.mix names a kind the primary directory lacks")
    validation = {k: config["data"]["directory"] for k in STORES if k in manifest["stores"]["validation"]}
    extras = config["data"].get("extra", [])
    extra_mixes = [counts(e["mix"]) for e in extras]
    extra_train = []
    for e, m in zip(extras, extra_mixes):
        folder = root / e["directory"]
        if set(e["mix"]) - set(STORES) or any(v < 0 for v in m.values()):
            raise ValueError("Invalid extra mix: " + e["directory"])
        if folder.resolve() == data_dir.resolve() or file_sha(folder / "manifest.json") != e["manifest_sha256"]:
            raise ValueError("Extra pinyin data is the primary directory or its manifest changed: " + e["directory"])
        extra_manifest = read(folder / "manifest.json")
        if (extra_manifest.get("format") != DATA_FORMAT or extra_manifest.get("status") != "complete"
                or extra_manifest["tokenizer_sha256"] != manifest["tokenizer_sha256"]):
            raise ValueError("Incomplete, unsupported or other-tokenizer extra data: " + e["directory"])
        if any(v and k not in extra_manifest["stores"]["train"] for k, v in m.items()):
            raise ValueError("Extra mix names a kind the directory lacks: " + e["directory"])
        required[folder / "manifest.json"] = e["manifest_sha256"]
        for split, stores in extra_manifest["stores"].items():
            for kind, record in stores.items():
                if split == "train" and not m.get(kind):
                    continue
                for name, digest in record["files"].items():
                    required[folder / kind / name] = digest
        for kind in extra_manifest["stores"]["validation"]:
            validation.setdefault(kind, e["directory"])
        extra_train.append({k: r["examples"] for k, r in extra_manifest["stores"]["train"].items() if k in STORES})
    if verify_files:
        for path, digest in required.items():
            if file_sha(path) != digest:
                raise ValueError("Changed training dependency: " + str(path))
    distillation = config.get("distillation")
    if distillation is not None:
        if not 0 < distillation["alpha"] <= 1 or distillation["temperature"] <= 0:
            raise ValueError("distillation needs 0 < alpha <= 1 and temperature > 0")
        required[root / distillation["teacher"]] = distillation["teacher_sha256"]
        if verify_files and file_sha(root / distillation["teacher"]) != distillation["teacher_sha256"]:
            raise ValueError("Changed training dependency: " + str(root / distillation["teacher"]))
    code = {name: file_sha(ROOT / name) for name in SOURCE_FILES}
    signatures = {"data": config["data"]["manifest_sha256"], "source": init["checkpoint_sha256"],
                  "code": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()}
    if distillation is not None:
        signatures["teacher"] = distillation["teacher_sha256"]
    train = {k: manifest["stores"]["train"][k]["examples"] for k in STORES if k in held}
    passes = {k: s["max_steps"] * v / train[k] for k, v in mix.items() if v}
    flags = [e.get("ce_only", False) for e in extras]
    if any(type(f) is not bool for f in flags):
        raise ValueError("data.extra ce_only is true or false")
    if any(flags) and distillation is None:
        raise ValueError("data.extra ce_only needs a [distillation] section")
    extra = {}
    if any(flags):
        extra["ce_only_sources"] = [i for i, f in enumerate(flags, 1) if f]
    if extras:
        signatures["extra_data"] = [e["manifest_sha256"] for e in extras]
        for i, (m, examples) in enumerate(zip(extra_mixes, extra_train), 1):
            passes.update({f"{k}@{i}": s["max_steps"] * v / examples[k] for k, v in m.items() if v})
        extra["sources"] = [{"directory": config["data"]["directory"], "mix": mix}] + [
            {"directory": e["directory"], "mix": m} for e, m in zip(extras, extra_mixes)]
        extra["extra_train_examples"] = extra_train
        named = {k for m in [mix] + extra_mixes for k in m}
        mix = {k: sum(m.get(k, 0) for m in [mix] + extra_mixes) for k in STORES if k in named}
    batch = sum(mix.values())
    if distillation is not None and set(distillation.get("ce_only_kinds", ())) - set(STORES):
        raise ValueError("Unknown kind in distillation.ce_only_kinds")
    if any(k != "plain" and k not in validation and v for k, v in mix.items()):
        raise ValueError("A trained kind has no validation store")
    if arch == model_loop_arch2.ARCHITECTURE:
        params = model_loop_arch2.parameter_count_for(model)
    elif arch == model_zh_v3.ARCHITECTURE:
        params = model_zh_v3.parameter_count_for(model)
    else:
        params = SHAPES[12288][1]
    return {"stage": STAGE, **({"architecture": arch} if arch != ARCHITECTURE else {}), "parameters": params,
            "settings": s, "mix": mix, "batch": batch,
            "distillation": distillation, "validation_sources": validation,
            "signatures": signatures, "code_sha256": code, "train_examples": train, "passes": passes,
            "tokenizer_sha256": manifest["tokenizer_sha256"], **extra,
            "required_files": {Path(p).resolve().as_posix(): h for p, h in required.items()}}


def initial_state():
    return {"step": 0, "training_seconds": 0.0, "evaluations": [],
            "totals": {k: {"examples": 0, "supervised_tokens": 0, "loss_sum": 0.0} for k in STORES}}


def distilled_loss(logits, teacher_logits, labels, alpha, temperature):
    """Sums over supervised positions: (mixed loss, cross-entropy, KL at temperature T scaled by T^2)."""
    valid = labels != -100
    student, teacher = logits[valid].float(), teacher_logits[valid].float()
    ce = torch.nn.functional.cross_entropy(student, labels[valid], reduction="sum")
    target = torch.log_softmax(teacher / temperature, -1)
    kl = (target.exp() * (target - torch.log_softmax(student / temperature, -1))).sum() * temperature ** 2
    return (1 - alpha) * ce + alpha * kl, ce, kl


def _dual_distilled_loss(model, full_logits, fast_logits, teacher_logits, labels, alpha, temperature):
    """Combined full + fast-exit distillation loss with stopgrad full->fast self-KL."""
    loss_full, ce_full, kl_full = distilled_loss(full_logits, teacher_logits, labels, alpha, temperature)
    loss_fast, _, _ = distilled_loss(fast_logits, teacher_logits, labels, alpha, temperature)
    w = model.config.fast_exit_weight
    loss_sum = (1.0 - w) * loss_full + w * loss_fast
    kl_w = model.config.fast_self_kl_weight
    if kl_w > 0.0:
        valid = labels != -100
        p_full_log = torch.nn.functional.log_softmax(full_logits[valid].float().detach(), -1)
        p_fast_log = torch.nn.functional.log_softmax(fast_logits[valid].float(), -1)
        self_kl = (p_full_log.exp() * (p_full_log - p_fast_log)).sum()
        loss_sum = loss_sum + kl_w * self_kl
    return loss_sum, ce_full, kl_full


def update(model, optimizer, batches, plan, device, precision, teacher=None):
    s = plan["settings"]
    d = plan.get("distillation")
    dual = bool(getattr(model, "has_fast_exit", False))
    tokens = {k: int((b["labels"] != -100).sum()) for k, b in batches.items()}
    total = sum(tokens.values())
    if total <= 0:
        raise ValueError("No supervised targets")
    optimizer.zero_grad(set_to_none=True)
    sums, kls = {}, {}
    for kind, batch in batches.items():
        if not tokens[kind]:
            continue
        ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with amp_context(device, precision):
            hard = batch.get("hard")
            if teacher is None or kind in d.get("ce_only_kinds", ()) or (hard is not None and bool(hard.all())):
                loss_sum = ce_sum = model(ids, labels)["loss_sum"]
            elif hard is None or not bool(hard.any()):
                with torch.no_grad():
                    teacher_logits = teacher(ids)
                if dual:
                    full_logits, fast_logits = model.forward_dual(ids)
                    loss_sum, ce_sum, kl_sum = _dual_distilled_loss(
                        model, full_logits, fast_logits, teacher_logits, labels, d["alpha"], d["temperature"]
                    )
                elif getattr(model, "has_mtp", False):
                    logits, mtp_extra = model.forward_kd_with_mtp(
                        ids, labels, teacher_logits, d["alpha"], d["temperature"]
                    )
                    loss_sum, ce_sum, kl_sum = distilled_loss(logits, teacher_logits, labels, d["alpha"],
                                                              d["temperature"])
                    loss_sum = loss_sum + mtp_extra
                else:
                    loss_sum, ce_sum, kl_sum = distilled_loss(model(ids), teacher_logits, labels, d["alpha"],
                                                              d["temperature"])
                kls[kind] = (float(kl_sum.detach()), tokens[kind])
            else:
                hard = hard.to(device)
                with torch.no_grad():
                    teacher_logits = teacher(ids)
                if dual:
                    full_logits, fast_logits = model.forward_dual(ids)
                    loss_sum, ce_soft, kl_sum = _dual_distilled_loss(
                        model, full_logits[~hard], fast_logits[~hard], teacher_logits[~hard], labels[~hard],
                        d["alpha"], d["temperature"]
                    )
                    hard_labels = labels[hard]
                    valid = hard_labels != -100
                    ce_hard_full = torch.nn.functional.cross_entropy(
                        full_logits[hard][valid].float(), hard_labels[valid], reduction="sum"
                    )
                    ce_hard_fast = torch.nn.functional.cross_entropy(
                        fast_logits[hard][valid].float(), hard_labels[valid], reduction="sum"
                    )
                    w = model.config.fast_exit_weight
                    ce_hard = (1.0 - w) * ce_hard_full + w * ce_hard_fast
                    if model.config.fast_self_kl_weight > 0.0:
                        p_full_log = torch.nn.functional.log_softmax(full_logits[hard][valid].float().detach(), -1)
                        p_fast_log = torch.nn.functional.log_softmax(fast_logits[hard][valid].float(), -1)
                        ce_hard = ce_hard + model.config.fast_self_kl_weight * (
                            p_full_log.exp() * (p_full_log - p_fast_log)
                        ).sum()
                    loss_sum = loss_sum + ce_hard
                    ce_sum = ce_soft + ce_hard_full
                else:
                    if getattr(model, "has_mtp", False):
                        logits, mtp_extra = model.forward_kd_with_mtp(
                            ids, labels, teacher_logits, d["alpha"], d["temperature"], hard=hard
                        )
                    else:
                        logits = model(ids)
                        mtp_extra = None
                    loss_sum, ce_soft, kl_sum = distilled_loss(logits[~hard], teacher_logits[~hard], labels[~hard],
                                                               d["alpha"], d["temperature"])
                    hard_labels = labels[hard]
                    valid = hard_labels != -100
                    ce_hard = torch.nn.functional.cross_entropy(logits[hard][valid].float(), hard_labels[valid],
                                                                reduction="sum")
                    loss_sum = loss_sum + ce_hard
                    if mtp_extra is not None:
                        loss_sum = loss_sum + mtp_extra
                    ce_sum = ce_soft + ce_hard
                kls[kind] = (float(kl_sum.detach()), int((labels[~hard] != -100).sum()))
            if s["normalization"] == "tokens":
                loss = loss_sum / total
            else:
                loss = loss_sum * (plan["mix"][kind] / plan["batch"]) / tokens[kind]
        loss.backward()
        sums[kind] = float(ce_sum.detach())
    if not all(math.isfinite(v) for v in sums.values()):
        raise FloatingPointError("Non-finite training loss")
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"], error_if_nonfinite=True))
    optimizer.step()
    return {"loss": sum(sums.values()) / total, "grad_norm": grad_norm, "supervised_tokens": total,
            "kinds": {k: {"loss": sums[k] / tokens[k], "supervised_tokens": tokens[k],
                          "examples": len(batches[k]["lengths"]),
                          **({"kl": kls[k][0] / max(kls[k][1], 1)} if k in kls else {})} for k in sums}}


def validation_sets(directory, plan, seed, root=ROOT):
    """Validation stores: the primary `directory`, or plan["validation_sources"] (kind -> directory
    relative to root) when the plan has it."""
    out = {}
    sources = plan.get("validation_sources")
    for kind in STORES:
        if sources is None and kind == "typo":
            continue
        if sources is not None and kind not in sources:
            continue
        folder = Path(directory) if sources is None else Path(root) / sources[kind]
        store = Store(folder / kind, "validation")
        indices = range(len(store))
        if kind == "plain" and len(store) > plan["settings"]["validation_plain_examples"]:
            rng = np.random.default_rng([seed, 7])
            indices = sorted(rng.choice(len(store), plan["settings"]["validation_plain_examples"], replace=False))
        out[kind] = (store, [int(i) for i in indices])
    return out


@torch.no_grad()
def evaluate(model, sets, batch_size, device, limit=0):
    collate, report = TaskCollator(128), {}
    for kind, (store, indices) in sets.items():
        if limit:
            indices = indices[:limit]
        nll, count, exact, examples = 0.0, 0, 0, 0
        for start in range(0, len(indices), batch_size):
            samples = [shifted(*store.get(i)) for i in indices[start:start + batch_size]]
            batch = collate(samples)
            ids, labels = batch["input_ids"].to(device), batch["labels"].to(device)
            logits = model(ids).float()
            valid = labels != -100
            losses = torch.nn.functional.cross_entropy(logits[valid], labels[valid], reduction="sum")
            nll += float(losses)
            count += int(valid.sum())
            hit = (logits.argmax(-1) == labels) | ~valid
            exact += int(hit.all(dim=1).sum())
            examples += len(samples)
        report[kind] = {"loss": nll / count, "supervised_tokens": count, "examples": examples}
        if kind != "plain":
            report[kind]["tf_exact"] = exact / examples
    return report


def load_source(model, path, arch=ARCHITECTURE):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg_cls = FAMILIES[arch][0]
    if saved.get("architecture") != arch or cfg_cls(**saved["model_config"]) != model.config:
        raise ValueError(f"Source checkpoint is not the {arch} shape")
    model.load_state_dict(saved["model"], strict=True)
    return {"step": saved.get("step"), "format": saved.get("format"),
            "pretraining": saved.get("pretraining", {}).get("stage")}


def load_teacher(path, plan, device):
    """The frozen distillation teacher: a 12K tiny_gpt_zh200m or tiny_gpt_zh800m with this data's tokenizer."""
    from vimeml.training.zh_desktop import desktop_family
    saved = torch.load(path, map_location="cpu", weights_only=True)
    family = desktop_family(saved)
    if family is None:
        raise ValueError("The teacher is not a tiny_gpt_zh200m or tiny_gpt_zh800m checkpoint")
    if (saved.get("tokenizer_identity") or {}).get("tokenizer_model_sha256") != plan["tokenizer_sha256"]:
        raise ValueError("The teacher's tokenizer differs from the data's")
    teacher = family[1](family[0](**saved["model_config"]))
    teacher.load_state_dict(saved["model"], strict=True)
    teacher.to(device).eval().requires_grad_(False)
    return teacher, {"step": saved.get("step"), "parameters": sum(p.numel() for p in teacher.parameters())}


def identity(plan):
    return {"tokenizer_model_sha256": plan["tokenizer_sha256"], "vocab_size": 12288, "special_ids": SPECIAL}


def checkpoint_payload(model, optimizer, state, config, plan, precision, source):
    arch = config.get("architecture", ARCHITECTURE)
    fmt = FAMILIES[arch][2]
    return {"format": fmt, "architecture": arch, "model": model.state_dict(),
            "model_config": model.configuration(), "optimizer": optimizer.state_dict(), "config": config,
            "signatures": plan["signatures"], "precision": precision, "step": state["step"],
            "training_state": copy.deepcopy(state),
            "posttraining": {"stage": STAGE, "mix": plan["mix"], "distillation": plan.get("distillation")},
            "initialization": {"mode": "checkpoint", "source": source, "optimizer": "fresh_AdamW"},
            "tokenizer_identity": identity(plan),
            "scheduler": {"step": state["step"], "max_steps": plan["settings"]["max_steps"], "name": "cosine"}}


def run(config, resume=False, root=ROOT, log=print):
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter
    from vimeml.posttraining.infer import fp32_evaluation
    root = Path(root)
    output, log_dir = root / config["output_dir"], root / config["log_dir"]
    if not resume and ((output.exists() and any(output.iterdir())) or (log_dir.exists() and any(log_dir.iterdir()))):
        raise ValueError("A fresh run requires empty output and log directories")
    log("Verifying the source checkpoint and pinyin data...")
    plan = build_plan(config, root, verify_files=True)
    s = plan["settings"]
    torch.set_num_threads(s["cpu_threads"])
    torch.manual_seed(s["seed"])
    device = torch.device(s["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("A GPU is required for formal training")
    precision = resolve_precision(device, s["precision"])
    torch.set_float32_matmul_precision("high")
    arch = config.get("architecture", ARCHITECTURE)
    cfg_cls, model_cls, fmt = FAMILIES[arch]
    model = model_cls(cfg_cls(**config["model"]))
    source = load_source(model, root / config["initialization"]["checkpoint"], arch)
    model.to(device)
    optimizer = optimizer_for(model, s, device)
    teacher = teacher_info = None
    if plan.get("distillation"):
        teacher, teacher_info = load_teacher(root / plan["distillation"]["teacher"], plan, device)
    state = initial_state()
    if resume:
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if (saved.get("format") != fmt or saved["config"] != config or saved["signatures"] != plan["signatures"]
                or saved["precision"] != precision or saved["step"] != saved["training_state"]["step"]):
            raise ValueError("Resume requires identical config, code, data and precision")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        state = copy.deepcopy(saved["training_state"])
        del saved
    smoke = s.get("smoke_updates", 0)
    end = smoke or s["max_steps"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    write_json(output / "plan.json", plan)
    compilation = None
    if config["runtime"]["compile_backbone"]:
        from vimeml.training.runtime_v2 import compile_backbone
        compilation = compile_backbone(model)
    environment = {"torch": str(torch.__version__), "cuda": torch.version.cuda, "device": str(device),
                   "precision": precision, "parameters": model.parameter_count(), "source": source,
                   "compilation": compilation, "smoke_updates": smoke, "teacher": teacher_info}
    if device.type == "cuda":
        environment["gpu"] = torch.cuda.get_device_name(device)
    write_json(output / "environment.json", environment)
    data_dir = root / config["data"]["directory"]
    sources = plan.get("sources") or [{"directory": config["data"]["directory"], "mix": plan["mix"]}]
    schedule = Schedule(data_dir, sources[0]["mix"], s["seed"], s["prefix_crop_probability"],
                        [(root / x["directory"], x["mix"]) for x in sources[1:]], plan.get("ce_only_sources", ()))
    sets = validation_sets(data_dir, plan, s["seed"], root)
    limit = s.get("smoke_validation_examples", 0)
    writer = SummaryWriter(str(log_dir), purge_step=state["step"] + 1 if resume else None, flush_secs=5)
    metrics = (output / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)
    requested = False
    handlers = {}

    def request_stop(signum, frame):
        nonlocal requested
        if requested:
            raise KeyboardInterrupt("Second interrupt; keep last committed checkpoint")
        requested = True
        log("Saving after the current update")
    for sig in (signal.SIGINT, signal.SIGTERM):
        handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, request_stop)

    def save(name="last"):
        atomic_checkpoint(output / f"{name}.pt", checkpoint_payload(model, optimizer, state, config, plan,
                                                                    precision, source))

    def keep():
        atomic_checkpoint(output / f"step-{state['step']:06d}.pt",
                          {"format": fmt, "architecture": arch, "model": model.state_dict(),
                           "model_config": model.configuration(), "step": state["step"],
                           "posttraining": {"stage": STAGE, "mix": plan["mix"]}, "signatures": plan["signatures"],
                           "tokenizer_identity": identity(plan)})

    def evaluation():
        if any(r["step"] == state["step"] for r in state["evaluations"]):
            return
        with fp32_evaluation(model):
            report = evaluate(model, sets, s["validation_batch"], device, limit)
        report = {"step": state["step"], **report}
        state["evaluations"].append(report)
        write_json(output / "evaluations.json", state["evaluations"])
        kinds = [k for k in STORES if k in report]
        for kind in kinds:
            writer.add_scalar(f"{kind}/validation_loss", report[kind]["loss"], state["step"])
            if "tf_exact" in report[kind]:
                writer.add_scalar(f"{kind}/validation_tf_exact", report[kind]["tf_exact"], state["step"])
        log(f"[eval step {state['step']}] " + " ".join(
            f"{k}={report[k]['loss']:.4f}" + (f"/{report[k]['tf_exact']:.3f}" if "tf_exact" in report[k] else "")
            for k in kinds))
        model.train()

    options = {"num_workers": s["num_workers"], "pin_memory": device.type == "cuda"}
    if s["num_workers"]:
        options.update(multiprocessing_context="spawn", prefetch_factor=4, persistent_workers=True)
    try:
        if teacher is not None and not (output / "teacher_validation.json").exists():
            write_json(output / "teacher_validation.json", evaluate(teacher, sets, s["validation_batch"], device, limit))
            log("Teacher validation written")
        evaluation()
        if not resume:
            save()
        loader = DataLoader(schedule, batch_size=None, sampler=range(state["step"], end), **options)
        model.train()
        for batches in loader:
            if requested:
                break
            began = time.perf_counter()
            rate = learning_rate(state["step"] + 1, s)
            for group in optimizer.param_groups:
                group["lr"] = rate
            result = update(model, optimizer, batches, plan, device, precision, teacher)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            state["step"] += 1
            seconds = time.perf_counter() - began
            state["training_seconds"] += seconds
            for kind, r in result["kinds"].items():
                totals = state["totals"].setdefault(kind, {"examples": 0, "supervised_tokens": 0, "loss_sum": 0.0})
                totals["examples"] += r["examples"]
                totals["supervised_tokens"] += r["supervised_tokens"]
                totals["loss_sum"] += r["loss"] * r["supervised_tokens"]
            if state["step"] % s["log_every"] == 0:
                latest = {"step": state["step"], "learning_rate": rate, "seconds": seconds, **result}
                metrics.write(json.dumps(latest) + "\n")
                writer.add_scalar("train/loss", result["loss"], state["step"])
                for kind, r in result["kinds"].items():
                    writer.add_scalar(f"{kind}/train_loss", r["loss"], state["step"])
                    if "kl" in r:
                        writer.add_scalar(f"{kind}/train_kl", r["kl"], state["step"])
                writer.add_scalar("optimizer/learning_rate", rate, state["step"])
                writer.add_scalar("optimizer/grad_norm", result["grad_norm"], state["step"])
                rate_per_s = state["step"] / state["training_seconds"]
                write_json(output / "progress.json", {
                    "status": "running", "step": state["step"], "max_steps": end, "latest": latest,
                    "passes": schedule.epochs(state["step"]),
                    "training_only_eta_seconds": (end - state["step"]) / rate_per_s if rate_per_s else None})
                log(f"step={state['step']}/{end} loss={result['loss']:.4f} " + " ".join(
                    f"{k}={r['loss']:.3f}" for k, r in result["kinds"].items()) + f" seconds={seconds:.3f}")
            if state["step"] % s["eval_every"] == 0 or state["step"] == end:
                evaluation()
            if state["step"] % s["keep_every"] == 0 or state["step"] == end:
                keep()
            if state["step"] % s["checkpoint_every"] == 0:
                save()
        terminal = ("smoke_complete" if smoke else "complete") if state["step"] == end else "interrupted"
        save()
        if terminal != "interrupted":
            save("final")
        result = {"status": terminal, "step": state["step"], "max_steps": end, "totals": state["totals"],
                  "training_seconds": state["training_seconds"], "evaluations": state["evaluations"],
                  "checkpoints": sorted(p.name for p in output.glob("*.pt"))}
        if device.type == "cuda":
            result["peak_allocated_MiB"] = torch.cuda.max_memory_allocated(device) / 2**20
        write_json(output / "summary.json", result)
        write_json(output / "progress.json", result)
        return result
    except BaseException as error:
        write_json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__,
                                              "error": str(error), "last_committed_step": state["step"],
                                              "safe_resume_checkpoint": str(output / "last.pt")})
        raise
    finally:
        writer.close()
        metrics.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
