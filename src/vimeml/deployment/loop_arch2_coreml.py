"""Looped Arch2 Core ML deployment: inference bundle, FP32 references, stateless & KV-batch v4 graphs.

Supports unshared GQA Arch2 models (`none`), weight-tied loops (`cycle`, `adjacent`) with optional
step RMSNorm, tanh anchor injection, rank-16 LoRA adapters, and cross-loop KV cache sharing
(`share_loop_kv`). Preserves exact numerical parity with `LoopArch2Decoder.forward` and
`LoopArch2Decoder.forward_cached` without altering or retraining any checkpoint.
"""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from torch import nn

from vimeml.deployment import v2
from vimeml.deployment.bundle import environment, fresh_directory, read_json, write_json
from vimeml.deployment.coreml import coremltools, inspect_spec
from vimeml.deployment.v4_coreml import error_distribution, summarize_errors
from vimeml.deployment.validation import numeric_error
from vimeml.training.data import file_sha
from vimeml.training.joint_zh13 import SPECIAL
from vimeml.training.model_loop_arch2 import ARCHITECTURE, FORMAT as CHECKPOINT_FORMAT, LoopArch2Config, LoopArch2Decoder

RELEASE_PREFIX = "vimeml-zh-loop20m"
BUNDLE_FORMAT = "vimeml_inference_bundle_loop_arch2_v1"
STATELESS_FORMAT = "vimeml_coreml_loop_arch2_stateless_v1"
STATELESS_ALIGNMENT_FORMAT = "vimeml_alignment_loop_arch2_v1"
KV_FORMAT = "vimeml_coreml_zh_loop_arch2_kv_batch_v4"
KV_MERGED_FORMAT = "vimeml_coreml_zh_loop_arch2_kv_batch_v4_merged"
KV_ALIGNMENT_FORMAT = "vimeml_kv_batch_alignment_loop_arch2_v4"
REFERENCE_FORMAT = "vimeml_loop_arch2_mac_preparation_reference_v1"

DEPLOYED_RECIPE = "int8-b32"
WEIGHT_THRESHOLD = 2048
EMBEDDING = "model_token_embedding_weight"
FUNCTIONS = ("logits", "scored", "score", "prefix")
STEP_INPUTS = ("input_ids", "position", "key_cache", "value_cache", "prefix_length", "prefix_key", "prefix_value")
SCORE_INPUTS = ("input_ids", "targets", "prefix_length", "prefix_key", "prefix_value")
PREFIX_INPUTS = ("input_ids", "prefix_length", "prefix_key", "prefix_value")
INPUTS = {"logits": STEP_INPUTS, "scored": STEP_INPUTS + ("allowed",), "score": SCORE_INPUTS, "prefix": PREFIX_INPUTS}
KV_INPUTS = ("key_cache", "value_cache", "prefix_key", "prefix_value")
KV_OUTPUTS = ("new_key", "new_value")

MAX_BATCH = 16
MAX_ALLOWED = 1024
SCORE_ROWS = 16
TOLERANCE = 3e-4
SUM_TOLERANCE = 1e-3
MASKED = -1e9

VARIANTS = {
    "fp32kv": {"kv": "fp32", "compute": "fp32", "tolerance": TOLERANCE, "sum_tolerance": SUM_TOLERANCE},
    "fp16kv": {"kv": "fp16", "compute": "fp32", "tolerance": 1e-2, "sum_tolerance": 1e-2},
}
TEXT = (
    "你好，我想找一家离地铁站近一点的酒店，晚上想吃火锅，你有推荐的餐馆吗？"
    "明天上午我们去故宫参观，下午再去逛街。"
)


def weight_bin_bytes(package: Path) -> int:
    weights_dir = Path(package) / "model.mlpackage/Data/com.apple.CoreML/weights"
    if not weights_dir.is_dir():
        return 0
    return sum(p.stat().st_size for p in weights_dir.rglob("*") if p.is_file())


def load_loop_checkpoint(checkpoint, tokenizer, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("format") != CHECKPOINT_FORMAT or saved.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Expected a {CHECKPOINT_FORMAT} checkpoint")
    identity = saved.get("tokenizer_identity")
    if identity is None:
        raise ValueError("Checkpoint has no tokenizer identity")
    tok_sha = file_sha(tokenizer)
    if tok_sha != identity["tokenizer_model_sha256"] or identity["special_ids"] != SPECIAL:
        raise ValueError("Tokenizer differs from the checkpoint tokenizer identity")
    model = LoopArch2Decoder(LoopArch2Config(**saved["model_config"]))
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer))
    meta = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha(checkpoint),
        "step": saved["step"],
        "arm": (saved.get("config") or {}).get("arm"),
        "posttraining": (saved.get("posttraining") or {}).get("stage"),
        "tokenizer_model_sha256": tok_sha,
    }
    return model, processor, meta


def export_bundle(checkpoint, tokenizer_dir, output, release_name: str, arm: str | None = None):
    """Strip optimizer state & duplicate lm_head weight into a self-contained FP32 bundle."""
    checkpoint, tokenizer_dir, output = map(Path, (checkpoint, tokenizer_dir, output))
    if output.exists():
        raise ValueError(f"Bundle output already exists: {output}")
    tok_path = tokenizer_dir / "tokenizer.model"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, processor, meta = load_loop_checkpoint(checkpoint, tok_path, "cpu")
    state = saved["model"]
    if not torch.equal(state["lm_head.weight"], state["token_embedding.weight"]):
        raise ValueError("Expected identical tied embedding/head tensors.")
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite learned weight.")
    if any(t.dtype != torch.float32 for t in state.values()):
        raise ValueError("Expected FP32 master weights in checkpoint.")

    weights = {name: value.detach().cpu().float().contiguous() for name, value in state.items() if name != "lm_head.weight"}
    cfg = model.config
    cache_shape = [model.kv_cache_layers, 1, cfg.n_kv_heads, cfg.context_length, cfg.head_dim]

    fresh_directory(output)
    torch.save(weights, output / "weights.pt")
    write_json(output / "config.json", model.configuration())
    shutil.copyfile(tok_path, output / "tokenizer.model")
    identity = saved["tokenizer_identity"]
    result = {
        "format": BUNDLE_FORMAT,
        "status": "complete",
        "architecture": ARCHITECTURE,
        "release_name": release_name,
        "arm": arm or meta.get("arm"),
        "precision": "fp32",
        "parameter_count": model.parameter_count(),
        "vocab_size": cfg.vocab_size,
        "context_length": cfg.context_length,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "n_layers": cfg.effective_layers,
        "n_physical_layers": cfg.n_physical_layers,
        "kv_cache_layers": model.kv_cache_layers,
        "share_loop_kv": cfg.share_loop_kv,
        "loop_schedule": cfg.loop_schedule,
        "n_loops": cfg.n_loops,
        "lora_rank": cfg.lora_rank,
        "cache_shape": cache_shape,
        "special_ids": dict(SPECIAL),
        "reserved_ids": identity.get("reserved_ids", {}),
        "source_checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_step": saved["step"],
        "posttraining": saved.get("posttraining"),
        "training_signatures": saved.get("signatures"),
        "tokenizer_identity": identity,
        "tied_lm_head": True,
        "files": v2.inventory(output, hashes=True),
        "environment": environment(),
        "policy": "Unique FP32 inference weights; no optimizer/RNG. Compatible with lm and single_bos_nl predict modes.",
    }
    write_json(output / "manifest.json", result)
    return result


def verify_bundle(path, hashes=True):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if (manifest.get("format") != BUNDLE_FORMAT or manifest.get("status") != "complete"
            or manifest.get("architecture") != ARCHITECTURE or not manifest.get("tied_lm_head")):
        raise ValueError("Unsupported/incomplete LoopArch2 bundle.")
    if set(manifest["files"]) != {"weights.pt", "config.json", "tokenizer.model"}:
        raise ValueError("Unexpected inference file list.")
    for name, entry in manifest["files"].items():
        if (path / name).stat().st_size != entry["bytes"] or (hashes and file_sha(path / name) != entry["sha256"]):
            raise ValueError(f"Bundle checksum mismatch: {name}")
    return manifest


class BundleLMLoop:
    """PyTorch CPU FP32 model loaded from a stripped LoopArch2 bundle."""

    def __init__(self, path):
        path = Path(path)
        manifest = verify_bundle(path, hashes=False)
        self.processor = spm.SentencePieceProcessor(model_file=str(path / "tokenizer.model"))
        self.special = {name: getattr(self.processor, f"{name}_id")() for name in ("pad", "unk", "bos", "eos")}
        cfg = LoopArch2Config(**read_json(path / "config.json"))
        self.model = LoopArch2Decoder(cfg).eval()
        state = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        if "lm_head.weight" in state:
            raise ValueError("Shared embedding must be stored only once.")
        loaded = self.model.load_state_dict(state, strict=False)
        if loaded.missing_keys != ["lm_head.weight"] or loaded.unexpected_keys:
            raise ValueError(f"Unexpected inference weights: {loaded}")
        if (self.special != manifest["special_ids"] or self.special != SPECIAL
                or self.processor.vocab_size() != cfg.vocab_size
                or self.model.parameter_count() != manifest["parameter_count"]):
            raise ValueError("Bundle model/tokenizer contract mismatch.")
        self.metadata = {
            "architecture": ARCHITECTURE,
            "release_name": manifest["release_name"],
            "arm": manifest.get("arm"),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "checkpoint_step": manifest["checkpoint_step"],
            "tokenizer_sha256": manifest["files"]["tokenizer.model"]["sha256"],
            "bundle_manifest_sha256": file_sha(path / "manifest.json"),
            "model": self.model.configuration(),
            "kv_cache_layers": self.model.kv_cache_layers,
            "n_kv_heads": cfg.n_kv_heads,
            "n_heads": cfg.n_heads,
            "head_dim": cfg.head_dim,
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "precision": "fp32",
            "device": "cpu",
            "environment": environment(),
        }

    def loaded(self):
        meta = {
            "checkpoint": None,
            "checkpoint_sha256": self.metadata["checkpoint_sha256"],
            "step": self.metadata["checkpoint_step"],
            "arm": self.metadata["arm"],
            "tokenizer_model_sha256": self.metadata["tokenizer_sha256"],
            "forward": {k: v for k, v in self.metadata.items() if k not in ("model", "environment")},
        }
        return self.model, self.processor, meta


def prepare_reference(bundle, output, text: str = TEXT):
    """Build PyTorch FP32 reference fixtures (stateless + 128-step forward_cached parity)."""
    bundle, output = Path(bundle), Path(output)
    if output.exists():
        raise ValueError(f"Reference output exists: {output}")
    lm = BundleLMLoop(bundle)
    model, sp = lm.model.float().eval(), lm.processor
    ctx = model.config.context_length
    content = sp.encode(text * 8, out_type=int)
    bos, pad = sp.bos_id(), sp.pad_id()
    if (bos, pad) != (2, 0) or len(content) < ctx - 1:
        raise ValueError("Unexpected tokenizer specials or fixture text too short")
    short_len = min(16, ctx)
    cases = {"bos": [bos], "short": [bos, *content[:short_len - 1]], "long": [bos, *content[:ctx - 1]]}
    cases["right_pad"] = cases["short"] + [pad] * (ctx - len(cases["short"]))
    cases["changed_future"] = cases["short"] + content[:ctx - len(cases["short"])]
    arrays = {}
    with torch.inference_mode():
        for name, ids in cases.items():
            inputs = torch.tensor([ids], dtype=torch.int32)
            arrays[f"{name}_input_ids"] = inputs.numpy()
            arrays[f"{name}_logits"] = model(inputs.long()).numpy()
        cache, steps = model.new_cache(), []
        long_ids = torch.tensor([cases["long"]], dtype=torch.int32)
        for position in range(long_ids.shape[1]):
            steps.append(model.forward_cached(long_ids[:, position:position + 1], cache))
        arrays["long_kv_step_logits"] = torch.cat(steps, dim=1).numpy()
    worst = float(np.abs(arrays["long_kv_step_logits"] - arrays["long_logits"]).max())
    if worst > TOLERANCE:
        raise ValueError(f"forward_cached differs from forward by {worst}")
    output.mkdir(parents=True)
    np.savez_compressed(output / "logits.npz", **arrays)
    info = {
        "format": REFERENCE_FORMAT,
        "release_name": lm.metadata["release_name"],
        "arm": lm.metadata["arm"],
        "checkpoint_step": lm.metadata["checkpoint_step"],
        "checkpoint_sha256": lm.metadata["checkpoint_sha256"],
        "tokenizer_sha256": lm.metadata["tokenizer_sha256"],
        "precision": "fp32",
        "device": "cpu",
        "torch_version": torch.__version__,
        "cases": {
            name: {"length": len(ids), "valid_prefix": len(cases["short"]) if name in {"right_pad", "changed_future"} else len(ids)}
            for name, ids in cases.items()
        },
        "kv_steps": {
            "case": "long",
            "array": "long_kv_step_logits",
            "max_abs_vs_stateless": worst,
            "method": "LoopArch2Decoder.forward_cached one token at a time from an empty cache",
        },
        "policy": "PyTorch preparation fixtures; not Core ML validation, production quality or device timing.",
    }
    write_json(output / "reference.json", info)
    return info


def read_reference(reference, lm):
    reference = Path(reference)
    info = read_json(reference / "reference.json")
    if (info.get("format") != REFERENCE_FORMAT
            or info["checkpoint_step"] != lm.metadata["checkpoint_step"]
            or info["checkpoint_sha256"] != lm.metadata["checkpoint_sha256"]
            or info["tokenizer_sha256"] != lm.metadata["tokenizer_sha256"]):
        raise ValueError("Reference belongs to another checkpoint/tokenizer.")
    with np.load(reference / "logits.npz", allow_pickle=False) as arrays:
        return info, {name: arrays[name] for name in arrays.files}


# ---- Core ML-traceable explicit GQA graphs -------------------------------------------------------

def _gqa_scores(query, key_t, heads, kv_heads, q_len):
    """[B, H, T, D] x [B|1, KV, D, K] -> [B, H, T, K] without repeat_interleave."""
    batch, _, _, head_dim = query.shape
    group = heads // kv_heads
    q_grp = query.reshape(batch, kv_heads, group * q_len, head_dim)
    scores = torch.matmul(q_grp, key_t)
    k_len = scores.shape[-1]
    return scores.reshape(batch, heads, q_len, k_len)


def _gqa_attend(weights, value, heads, kv_heads, q_len):
    """[B, H, T, K] x [B|1, KV, K, D] -> [B, H, T, D] without repeat_interleave."""
    batch, _, _, k_len = weights.shape
    group = heads // kv_heads
    head_dim = value.shape[-1]
    w_grp = weights.reshape(batch, kv_heads, group * q_len, k_len)
    out = torch.matmul(w_grp, value)
    return out.reshape(batch, heads, q_len, head_dim)


class LoopStatelessGraph(nn.Module):
    """Explicit causal attention stateless graph for any LoopArch2Decoder."""

    def __init__(self, model: LoopArch2Decoder):
        super().__init__()
        self.model = model.eval()
        cfg = model.config
        self.heads = cfg.n_heads
        self.kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, input_ids):
        batch, length = input_ids.shape
        steps = torch.arange(length, dtype=torch.int32, device=input_ids.device)
        positions = steps[None, :]
        hidden = self.model.embed(input_ids, positions)
        causal = (steps[None, :] > steps[:, None]).to(hidden.dtype)[None, None] * MASKED
        anchor = hidden
        written_keys: list[torch.Tensor] = []
        written_values: list[torch.Tensor] = []
        for step in self.model.exec_steps:
            hidden = self.model.step_prepare(step, hidden, anchor)
            if step.writes_kv:
                query, key, value = self.model.step_qkv(step, hidden, positions)
                assert len(written_keys) == step.cache_slot
                written_keys.append(key)
                written_values.append(value)
            else:
                key, value = written_keys[step.cache_slot], written_values[step.cache_slot]
                query, _, _ = self.model.step_qkv(step, hidden, positions, kv_dtype=key.dtype)
            scores = _gqa_scores(query, key.transpose(-2, -1), self.heads, self.kv_heads, length) * self.scale + causal
            attended = _gqa_attend(torch.softmax(scores, dim=-1), value, self.heads, self.kv_heads, length)
            hidden, anchor = self.model.step_finish(step, hidden, attended, anchor)
        return self.model.lm_head(self.model.final_norm(hidden))


@torch.inference_mode()
def trace_stateless(model: LoopArch2Decoder):
    g = LoopStatelessGraph(model).eval()
    ctx = model.config.context_length
    sample = torch.zeros((1, min(16, ctx)), dtype=torch.int32)
    traced = torch.jit.trace(g, sample)
    generator = torch.Generator().manual_seed(716)
    for length in sorted({1, min(7, ctx), ctx}):
        ids = torch.randint(model.config.vocab_size, (1, length), generator=generator, dtype=torch.int32)
        original = model(ids.long())
        for adapted in (g(ids), traced(ids)):
            torch.testing.assert_close(adapted, original, atol=TOLERANCE, rtol=TOLERANCE)
    return traced


def _layers(model: LoopArch2Decoder, input_ids, start, prefix, private):
    """Explicit GQA layers over shared prefix, optional per-row private cache, and current tokens.

    start: [B] or [1] int32 absolute start position.
    prefix: (length [1], key (L_kv,1,KV,P,D), value (L_kv,1,KV,P,D)).
    private: None or (position [B], key (L_kv,B,KV,S,D), value (L_kv,B,KV,S,D)).
    Returns (last hidden [B,T,d_model], new_key (L_kv,B,KV,T,D), new_value (L_kv,B,KV,T,D)).
    """
    cfg = model.config
    heads, kv_heads, head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    scale = 1.0 / math.sqrt(head_dim)
    batch, tokens = input_ids.shape
    steps = torch.arange(tokens, dtype=torch.int32, device=input_ids.device)
    positions = start[:, None] + steps[None, :]
    hidden = model.embed(input_ids, positions)
    anchor = hidden

    length, prefix_key, prefix_value = prefix
    p_index = torch.arange(prefix_key.shape[3], dtype=torch.int32, device=input_ids.device)
    prefix_mask = (p_index >= length).to(hidden.dtype)[None, None, None, :] * MASKED
    causal = (steps[None, :] > steps[:, None]).to(hidden.dtype)[None, None] * MASKED
    if private is not None:
        position, key_cache, value_cache = private
        s_index = torch.arange(key_cache.shape[3], dtype=torch.int32, device=input_ids.device)
        cache_mask = (s_index[None, :] >= position[:, None]).to(hidden.dtype)[:, None, None, :] * MASKED

    written_keys: list[torch.Tensor] = []
    written_values: list[torch.Tensor] = []
    for step in model.exec_steps:
        hidden = model.step_prepare(step, hidden, anchor)
        slot = step.cache_slot
        if step.writes_kv:
            query, key, value = model.step_qkv(step, hidden, positions)
            assert len(written_keys) == slot
            written_keys.append(key)
            written_values.append(value)
        else:
            key, value = written_keys[slot], written_values[slot]
            query, _, _ = model.step_qkv(step, hidden, positions, kv_dtype=key.dtype)

        parts = [
            (_gqa_scores(query, prefix_key[slot].transpose(-2, -1), heads, kv_heads, tokens) * scale + prefix_mask,
             prefix_value[slot]),
            (_gqa_scores(query, key.transpose(-2, -1), heads, kv_heads, tokens) * scale + causal,
             value),
        ]
        if private is not None:
            parts.append(
                (_gqa_scores(query, key_cache[slot].transpose(-2, -1), heads, kv_heads, tokens) * scale + cache_mask,
                 value_cache[slot])
            )
        top = parts[0][0].amax(-1, keepdim=True)
        for scores, _ in parts[1:]:
            top = torch.maximum(top, scores.amax(-1, keepdim=True))
        total = attended = None
        for scores, vals in parts:
            weights = torch.exp(scores - top)
            part_sum = weights.sum(-1, keepdim=True)
            part_out = _gqa_attend(weights, vals, heads, kv_heads, tokens)
            total = part_sum if total is None else total + part_sum
            attended = part_out if attended is None else attended + part_out
        attended = attended / total
        hidden, anchor = model.step_finish(step, hidden, attended, anchor)
    return hidden, torch.stack(written_keys), torch.stack(written_values)


class LoopStepGraphV4(nn.Module):
    def __init__(self, model: LoopArch2Decoder, head: str = "scored"):
        super().__init__()
        if head not in ("logits", "scored"):
            raise ValueError(head)
        self.model, self.head = model.eval(), head

    def forward(self, input_ids, position, key_cache, value_cache, prefix_length, prefix_key, prefix_value, allowed=None):
        hidden, keys, values = _layers(
            self.model, input_ids, prefix_length + position,
            (prefix_length, prefix_key, prefix_value), (position, key_cache, value_cache),
        )
        logits = self.model.lm_head(self.model.final_norm(hidden[:, -1]))
        if self.head == "scored":
            return torch.logsumexp(logits, -1), torch.index_select(logits, 1, allowed), keys, values
        return logits, keys, values


class LoopScoreGraphV4(nn.Module):
    def __init__(self, model: LoopArch2Decoder):
        super().__init__()
        self.model = model.eval()

    def forward(self, input_ids, targets, prefix_length, prefix_key, prefix_value):
        hidden, _, _ = _layers(self.model, input_ids, prefix_length, (prefix_length, prefix_key, prefix_value), None)
        logits = self.model.lm_head(self.model.final_norm(hidden))
        picked = torch.gather(logits, 2, targets.long().unsqueeze(-1)).squeeze(-1)
        return picked - torch.logsumexp(logits, -1)


class LoopPrefixGraphV4(nn.Module):
    def __init__(self, model: LoopArch2Decoder):
        super().__init__()
        self.model = model.eval()

    def forward(self, input_ids, prefix_length, prefix_key, prefix_value):
        _, keys, values = _layers(self.model, input_ids, prefix_length, (prefix_length, prefix_key, prefix_value), None)
        return keys, values


def graph(model: LoopArch2Decoder, function: str):
    if function == "prefix":
        return LoopPrefixGraphV4(model)
    if function == "score":
        return LoopScoreGraphV4(model)
    return LoopStepGraphV4(model, function)


# ---- Shape-parameterized KV feeds, runners, and parity checks -------------------------------------

class KVShape:
    def __init__(self, layers: int, kv_heads: int, head_dim: int, vocab: int, context: int):
        self.layers, self.kv_heads, self.head_dim, self.vocab, self.context = (
            layers, kv_heads, head_dim, vocab, context
        )

    @classmethod
    def from_model(cls, model: LoopArch2Decoder):
        c = model.config
        return cls(model.kv_cache_layers, c.n_kv_heads, c.head_dim, c.vocab_size, c.context_length)

    @classmethod
    def from_manifest(cls, manifest: dict):
        b = manifest["bundle"]
        m = b["model"]
        head_dim = b.get("head_dim") or (m["d_model"] // m["n_heads"])
        return cls(b["kv_cache_layers"], b["n_kv_heads"], head_dim, m["vocab_size"], m["context_length"])


def empty_cache(shape: KVShape, batch: int = 1, fill: float = 0.0):
    return np.full((shape.layers, batch, shape.kv_heads, 1, shape.head_dim), fill, np.float32)


def no_prefix(shape: KVShape, fill: float = 0.0):
    return {
        "prefix_length": np.zeros(1, np.int32),
        "prefix_key": empty_cache(shape, 1, fill),
        "prefix_value": empty_cache(shape, 1, -fill),
    }


def as_prefix(shape: KVShape, key, value, length=None, slots=None, fill: float = 0.0):
    n = key.shape[3]
    width = max(slots or n, n, 1)
    k = np.full((shape.layers, 1, shape.kv_heads, width, shape.head_dim), fill, np.float32)
    v = np.full_like(k, -fill)
    k[:, :, :, :n], v[:, :, :, :n] = key, value
    return {"prefix_length": np.array([n if length is None else length], np.int32), "prefix_key": k, "prefix_value": v}


def pack(shape: KVShape, states, width=None, fill: float = 0.0):
    width = max(width or 0, max((s[0].shape[2] for s in states), default=0), 1)
    k = np.full((shape.layers, len(states), shape.kv_heads, width, shape.head_dim), fill, np.float32)
    v = np.full_like(k, -fill)
    position = np.zeros(len(states), np.int32)
    for r, (sk, sv) in enumerate(states):
        n = sk.shape[2]
        k[:, r, :, :n], v[:, r, :, :n] = sk, sv
        position[r] = n
    return k, v, position


def _fp16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


class TorchRunnerLoop:
    def __init__(self, model: LoopArch2Decoder, kv: str = "fp32", graphs=None):
        self.shape = KVShape.from_model(model)
        self.graphs = graphs or {f: graph(model, f) for f in FUNCTIONS}
        self.kv = kv

    @torch.inference_mode()
    def __call__(self, function: str, feed: dict):
        if self.kv == "fp16":
            feed = {k: (_fp16(v) if k in KV_INPUTS else v) for k, v in feed.items()}
        t = lambda name: torch.as_tensor(np.ascontiguousarray(feed[name]))
        g = self.graphs[function]
        if function == "prefix":
            k, v = g(*(t(n) for n in PREFIX_INPUTS))
            out = {"new_key": k.numpy(), "new_value": v.numpy()}
        elif function == "score":
            out = {"target_logprobs": g(*(t(n) for n in SCORE_INPUTS)).float().numpy()}
        elif function == "scored":
            lse, picked, k, v = g(*(t(n) for n in STEP_INPUTS), t("allowed"))
            out = {"logsumexp": lse.numpy(), "allowed_logits": picked.numpy(), "new_key": k.numpy(), "new_value": v.numpy()}
        else:
            logits, k, v = g(*(t(n) for n in STEP_INPUTS))
            out = {"logits": logits.numpy(), "new_key": k.numpy(), "new_value": v.numpy()}
        if self.kv == "fp16":
            out = {k: (_fp16(v) if k in KV_OUTPUTS else v) for k, v in out.items()}
        return out


def verify_merged_kv(path):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if (manifest.get("format") != KV_MERGED_FORMAT or manifest.get("status") != "complete"
            or manifest.get("architecture") != ARCHITECTURE):
        raise ValueError(f"Incomplete/unsupported merged LoopArch2 KV package: {path}")
    if v2.inventory(path / "model.mlpackage") != manifest["package_files"]:
        raise ValueError(f"Package file inventory changed: {path}")
    return manifest


class CoreMLRunnerLoop:
    def __init__(self, path, compute_units: str = "CPU_ONLY", functions=FUNCTIONS):
        ct = coremltools()
        path = Path(path)
        self.manifest = verify_merged_kv(path)
        self.shape = KVShape.from_manifest(self.manifest)
        self.kv = np.float16 if self.manifest["variant"]["kv"] == "fp16" else np.float32
        unit = getattr(ct.ComputeUnit, compute_units)
        self.models = {
            f: ct.models.MLModel(str(path / "model.mlpackage"), compute_units=unit, function_name=f)
            for f in functions if f in self.manifest["functions"]
        }

    def __call__(self, function: str, feed: dict):
        filtered = {
            k: np.ascontiguousarray(v.astype(self.kv) if k in KV_INPUTS else v)
            for k, v in feed.items() if k in INPUTS[function]
        }
        out = self.models[function].predict(filtered)
        return {k: np.asarray(v, np.float32) for k, v in out.items()}


def first_scores(function, out):
    if function == "scored":
        return out["allowed_logits"] - out["logsumexp"][:, None]
    return out["logits"]


def prompt_call(runner, function, ids, allowed=None, fill: float = 0.0):
    shape = runner.shape
    feed = {
        "input_ids": np.array([ids], np.int32),
        "position": np.zeros(1, np.int32),
        "key_cache": empty_cache(shape, 1, fill),
        "value_cache": empty_cache(shape, 1, -fill),
        **no_prefix(shape, fill),
    }
    if function == "scored":
        feed["allowed"] = np.asarray([0] if allowed is None else allowed, np.int32)
    out = runner(function, feed)
    return out, as_prefix(shape, out["new_key"], out["new_value"])


def prefix_call(runner, ids, shared=None):
    shape = runner.shape
    feed = {"input_ids": np.array([ids], np.int32), **(shared or no_prefix(shape))}
    out = runner("prefix", feed)
    n = int(feed["prefix_length"][0])
    key = np.concatenate([feed["prefix_key"][:, :, :, :n], out["new_key"]], 3)
    value = np.concatenate([feed["prefix_value"][:, :, :, :n], out["new_value"]], 3)
    return as_prefix(shape, key, value)


def score_continuations(runner, prefix, continuations, rows: int = SCORE_ROWS, prefill: str = "scored"):
    shape = runner.shape
    prefix = [int(t) for t in prefix]
    if not prefix or any(not c for c in continuations):
        raise ValueError("Need a non-empty prefix and non-empty continuations.")
    if len(prefix) - 1 + max(len(c) for c in continuations) > shape.context:
        raise ValueError(f"prefix + continuation exceed {shape.context} tokens")
    calls, shared = 0, no_prefix(shape)
    if len(prefix) > 1:
        _, shared = prompt_call(runner, prefill, prefix[:-1])
        calls += 1
    scores = []
    for start in range(0, len(continuations), rows):
        part = continuations[start:start + rows]
        t = max(len(c) for c in part)
        ids = np.zeros((len(part), t), np.int32)
        targets = np.zeros_like(ids)
        for r, c in enumerate(part):
            ids[r, :len(c)] = [prefix[-1]] + list(c[:-1])
            targets[r, :len(c)] = c
        lp = np.asarray(runner("score", {"input_ids": ids, "targets": targets, **shared})["target_logprobs"], np.float64)
        calls += 1
        scores += [float(lp[r, :len(c)].sum()) for r, c in enumerate(part)]
    return scores, calls


class TorchReference:
    def __init__(self, model: LoopArch2Decoder):
        self.model = model

    @torch.inference_mode()
    def __call__(self, ids):
        return self.model(torch.as_tensor(np.asarray(ids)).long()).float().numpy()


def _full(reference, ids):
    return np.asarray(reference(np.asarray([ids], np.int32)), np.float32)[0]


def _log_softmax(x):
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))


class Judge:
    def __init__(self, strict: bool, tolerance: float = TOLERANCE):
        self.strict, self.tolerance = strict, tolerance
        self.worst, self.outside, self.rows = 0.0, 0, 0

    def __call__(self, got, want):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        error = float(np.abs(got - want).max())
        self.worst = max(self.worst, error)
        self.rows += 1
        if not np.allclose(got, want, atol=self.tolerance, rtol=self.tolerance):
            self.outside += 1
            if self.strict:
                raise AssertionError(f"differs by {error}")


def check_step(reference, runner, function: str, batch: int = 16, tokens: int = 1, prefix: int = 11,
               seed: int = 1118, strict: bool = True, tolerance: float = TOLERANCE):
    shape = runner.shape
    prefix = min(prefix, max(1, shape.context - 16))
    rng = np.random.default_rng(seed)
    own = [(3 * b) % 7 for b in range(batch)]
    ids = rng.integers(8, shape.vocab, (batch, prefix + max(own) + tokens)).astype(np.int32)
    ids[:, :prefix] = ids[0, :prefix]
    allowed = rng.choice(np.arange(8, shape.vocab), min(149, shape.vocab - 8), replace=False).astype(np.int32) if function == "scored" else None
    extra = {"allowed": allowed} if allowed is not None else {}
    judge = Judge(strict, tolerance)

    def want(seq):
        last = _full(reference, seq)[-1]
        return _log_softmax(last)[allowed] if allowed is not None else last

    out, _ = prompt_call(runner, function, ids[0, :prefix].tolist(), allowed, fill=30.0)
    judge(first_scores(function, out)[0], want(ids[0, :prefix]))
    shared = as_prefix(shape, out["new_key"], out["new_value"], slots=prefix + 2, fill=30.0)
    states = []
    for b in range(batch):
        n = own[b]
        if not n:
            states.append((np.zeros((shape.layers, shape.kv_heads, 0, shape.head_dim), np.float32),) * 2)
            continue
        o = runner(function, {
            "input_ids": ids[b:b + 1, prefix:prefix + n],
            "position": np.zeros(1, np.int32),
            "key_cache": empty_cache(shape, 1, 30.0),
            "value_cache": empty_cache(shape, 1, -30.0),
            **shared,
            **extra,
        })
        judge(first_scores(function, o)[0], want(ids[b, :prefix + n]))
        states.append((o["new_key"][:, 0], o["new_value"][:, 0]))
    k, v, position = pack(shape, states, max(own) + 2, fill=30.0)
    new = np.stack([ids[b, prefix + own[b]:prefix + own[b] + tokens] for b in range(batch)])
    o = runner(function, {"input_ids": new, "position": position, "key_cache": k, "value_cache": v, **shared, **extra})
    got = first_scores(function, o)
    for b in range(batch):
        judge(got[b], want(ids[b, :prefix + own[b] + tokens]))
    return {"kind": function, "batch": batch, "tokens": tokens, "prefix": prefix,
            "rows": judge.rows, "max_abs": judge.worst, "rows_outside_tolerance": judge.outside}


def check_score(reference, runner, seed: int = 1120, count: int = 37, prefix: int = 9,
                prefill: str = "scored", sum_tolerance: float = SUM_TOLERANCE):
    shape = runner.shape
    prefix = min(prefix, max(1, shape.context - 16))
    rng = np.random.default_rng(seed)
    worst, total = 0.0, 0
    for n in (prefix, 1):
        head = rng.integers(8, shape.vocab, n).tolist()
        conts = [rng.integers(8, shape.vocab, 1 + i % 12).tolist() for i in range(count)]
        got, _ = score_continuations(runner, head, conts, prefill=prefill)
        for c, g in zip(conts, got):
            seq = head + c
            lp = _log_softmax(_full(reference, seq))
            want = float(sum(lp[len(head) - 1 + j, c[j]] for j in range(len(c))))
            worst = max(worst, abs(g - want))
            total += 1
    return {"kind": "score", "continuations": total, "max_abs": worst,
            "tolerance_sum": sum_tolerance, "rows_outside_tolerance": 0 if worst <= sum_tolerance else 1}


def check_prefix(reference, runner, tolerance: float = TOLERANCE, seed: int = 1121):
    shape = runner.shape
    rng = np.random.default_rng(seed)
    judge = Judge(False, tolerance)
    worst_kv = 0.0
    pairs = ((11, 1), (11, 5), (1, 12), (min(64, shape.context - 8), 1), (3, 0))
    for first, more in pairs:
        if first + more + 4 > shape.context:
            continue
        ids = rng.integers(8, shape.vocab, first + more + 1).astype(np.int32)
        one = prefix_call(runner, ids[:first + more].tolist())
        built = prefix_call(runner, ids[:first].tolist())
        if more:
            padded = as_prefix(shape, built["prefix_key"], built["prefix_value"], slots=first + 2, fill=30.0)
            built = prefix_call(runner, ids[first:first + more].tolist(), padded)
        worst_kv = max(
            worst_kv,
            float(np.abs(one["prefix_key"] - built["prefix_key"]).max()),
            float(np.abs(one["prefix_value"] - built["prefix_value"]).max()),
        )
        want = _full(reference, ids)[-1]
        for shared in (one, built):
            padded = as_prefix(shape, shared["prefix_key"], shared["prefix_value"], slots=first + more + 3, fill=30.0)
            out = runner("logits", {
                "input_ids": ids[None, -1:],
                "position": np.zeros(1, np.int32),
                "key_cache": empty_cache(shape, 1, 30.0),
                "value_cache": empty_cache(shape, 1, -30.0),
                **padded,
            })
            judge(out["logits"][0], want)
    return {"kind": "prefix", "rows": judge.rows, "max_abs": judge.worst,
            "max_abs_kv_one_vs_extended": worst_kv, "rows_outside_tolerance": judge.outside}


CASES = ({"batch": 16}, {"batch": 1}, {"batch": 5, "tokens": 3}, {"batch": 16, "seed": 2026, "prefix": 64})


def run_checks(reference, runner, functions=FUNCTIONS, variant: str = "fp32kv", strict: bool = False):
    tol = VARIANTS[variant]
    checks = []
    for function in ("logits", "scored"):
        if function in functions:
            for case in CASES:
                checks.append(check_step(reference, runner, function, strict=strict, tolerance=tol["tolerance"], **case))
    if "score" in functions:
        for prefill in [f for f in ("scored", "prefix") if f in functions]:
            checks.append({**check_score(reference, runner, prefill=prefill, sum_tolerance=tol["sum_tolerance"]), "prefill": prefill})
    if "prefix" in functions and "logits" in functions:
        checks.append(check_prefix(reference, runner, tol["tolerance"]))
    return checks


def example_inputs(shape: KVShape, function: str, batch: int = 2, tokens: int = 3, slots: int = 4, prefix: int = 5):
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(8, shape.vocab, (batch, tokens), generator=g, dtype=torch.int32)
    pk = torch.randn(shape.layers, 1, shape.kv_heads, prefix, shape.head_dim, generator=g)
    pv = torch.randn(shape.layers, 1, shape.kv_heads, prefix, shape.head_dim, generator=g)
    plen = torch.tensor([prefix - 1], dtype=torch.int32)
    if function == "prefix":
        return ids[:1], plen, pk, pv
    if function == "score":
        return ids, torch.randint(8, shape.vocab, (batch, tokens), generator=g, dtype=torch.int32), plen, pk, pv
    position = torch.tensor([b % slots for b in range(batch)], dtype=torch.int32)
    k = torch.randn(shape.layers, batch, shape.kv_heads, slots, shape.head_dim, generator=g)
    v = torch.randn(shape.layers, batch, shape.kv_heads, slots, shape.head_dim, generator=g)
    ex = (ids, position, k, v, plen, pk, pv)
    return ex + (torch.tensor([5, 6, 7], dtype=torch.int32),) if function == "scored" else ex


def _tuple(x):
    return x if isinstance(x, tuple) else (x,)


@torch.inference_mode()
def trace_kv(model: LoopArch2Decoder, function: str):
    shape = KVShape.from_model(model)
    g = graph(model, function).eval()
    traced = torch.jit.trace(g, example_inputs(shape, function))
    for kw in ({"batch": 3, "tokens": 1, "slots": 7, "prefix": 2}, {"batch": 1, "tokens": 6, "slots": 1, "prefix": 9}):
        ex = example_inputs(shape, function, **kw)
        for a, b in zip(_tuple(traced(*ex)), _tuple(g(*ex))):
            torch.testing.assert_close(a, b, atol=TOLERANCE, rtol=TOLERANCE)
    return traced


class BatchBackendLoop:
    """`zh_search.search` backend wrapping TorchRunnerLoop or CoreMLRunnerLoop."""

    def __init__(self, runner, scored: bool = True):
        self.runner, self.scored = runner, scored
        self.shape = runner.shape
        self.function = "scored" if scored else "logits"
        self.prefix = no_prefix(self.shape)
        self.calls = self.rows = self.prefill_calls = 0

    def prefill(self, ids, allowed=None):
        out, self.prefix = prompt_call(self.runner, self.function, list(ids), allowed)
        self.prefill_calls += 1
        empty = np.zeros((self.shape.layers, self.shape.kv_heads, 0, self.shape.head_dim), np.float32)
        return torch.from_numpy(np.array(first_scores(self.function, out)[0])), (empty, empty)

    def decode(self, tokens, states, allowed=None):
        k, v, position = pack(self.shape, states)
        feed = {
            "input_ids": np.asarray(tokens, np.int32)[:, None],
            "position": position,
            "key_cache": k,
            "value_cache": v,
            **self.prefix,
        }
        if self.scored:
            feed["allowed"] = np.asarray(allowed, np.int32)
        out = self.runner(self.function, feed)
        self.calls += 1
        self.rows += len(states)
        new = [
            (np.concatenate([sk, out["new_key"][:, r]], 2), np.concatenate([sv, out["new_value"][:, r]], 2))
            for r, (sk, sv) in enumerate(states)
        ]
        return torch.from_numpy(np.array(first_scores(self.function, out))), new


# ---- Core ML stateless & KV-batch v4 conversion / LoRA-safe INT8 quantization ---------------------

def loop_parameter_selection(opt, model, block_size: int = 32, weight_threshold: int = WEIGHT_THRESHOLD):
    """Select eligible 2D parameter matrices (handling shared core multi-consumers and rank-16 LoRA)."""
    selected, excluded, configs = [], [], {}
    block_cfg = opt.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_block",
        block_size=block_size, weight_threshold=weight_threshold,
    )
    channel_cfg = opt.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel",
        weight_threshold=weight_threshold,
    )
    for name, entry in opt.get_weights_metadata(model, weight_threshold=weight_threshold).items():
        value = entry.val
        normalized = name.replace(".", "_")
        embedding = normalized.startswith(("model_token_embedding_weight", "model_position_embedding_weight"))
        consumers = [{"name": child.name, "type": child.op_type, "inputs": dict(child.params_name_mapping)}
                     for child in entry.child_ops]
        parameter = bool(consumers) and all(
            (child.op_type == "linear" and child.params_name_mapping.get("weight") == name)
            or (embedding and child.op_type == "gather" and child.params_name_mapping.get("x") == name)
            for child in entry.child_ops
        )
        record = {
            "name": name, "shape": list(value.shape), "elements": int(value.size),
            "dtype": str(value.dtype), "consumers": len(consumers),
        }
        if not parameter or value.ndim != 2 or not np.issubdtype(value.dtype, np.floating):
            record.update(reason="Structural constant, mask or non-matrix; left unchanged",
                          nonfinite_elements=int((~np.isfinite(value)).sum()))
            excluded.append(record)
        elif not np.isfinite(value).all():
            raise ValueError(f"Nonfinite learned parameter: {name}")
        elif value.size > weight_threshold:
            gran = "per_block" if all(d % block_size == 0 for d in value.shape) else "per_channel"
            record["granularity"] = gran
            selected.append(record)
            configs[name] = block_cfg if gran == "per_block" else channel_cfg
    if not selected:
        raise ValueError("No eligible parameter matrices.")
    return opt.OptimizationConfig(global_config=None, op_name_configs=configs), {
        "policy": "LoopArch2 finite linear matrices (per_block 32, per_channel fallback for rank-16 LoRA) + embedding.",
        "selected_constants": selected,
        "excluded_constants": excluded,
        "selected_elements": sum(item["elements"] for item in selected),
        "per_channel_constants": [s["name"] for s in selected if s["granularity"] == "per_channel"],
    }


def _finish_package(output: Path, model, fmt: str, metadata: dict):
    fresh_directory(output)
    model.save(str(output / "model.mlpackage"))
    files = v2.inventory(output / "model.mlpackage")
    write_json(output / "manifest.json", {
        "format": fmt,
        "status": "complete",
        "architecture": ARCHITECTURE,
        "release_name": metadata.get("bundle", {}).get("release_name", RELEASE_PREFIX),
        **metadata,
        "environment": environment(),
        "spec": inspect_spec(model),
        "package_files": files,
        "package_bytes": sum(entry["bytes"] for entry in files.values()),
        "weight_bin_bytes": weight_bin_bytes(output),
        "note": "Logical package bytes and weights/*.bin size; compiled .mlmodelc size measured separately.",
    })


def verify_package(path: Path, fmt: str):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if manifest.get("format") != fmt or manifest.get("status") != "complete" or manifest.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Incomplete/unsupported LoopArch2 Core ML package: {path}")
    if v2.inventory(path / "model.mlpackage") != manifest["package_files"]:
        raise ValueError(f"Package file inventory changed: {path}")
    return manifest


def convert_stateless(bundle, output):
    ct = coremltools()
    output = Path(output)
    if output.exists():
        raise ValueError(f"Conversion output exists: {output}")
    lm = BundleLMLoop(bundle)
    cfg = lm.model.config
    model = ct.convert(
        trace_stateless(lm.model),
        source="pytorch",
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32,
        inputs=[ct.TensorType(name="input_ids", shape=(1, ct.RangeDim(1, cfg.context_length, 16)), dtype=np.int32)],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
        skip_model_load=True,
    )
    model.short_description = f"{lm.metadata['release_name']} ({lm.metadata.get('arm')}) stateless FP32."
    model.user_defined_metadata["bundle_manifest_sha256"] = lm.metadata["bundle_manifest_sha256"]
    _finish_package(output, model, STATELESS_FORMAT, {
        "kind": "fp32",
        "minimum_ios": 18,
        "bundle": lm.metadata,
        "compute_units": "CPU_ONLY",
        "interface": {"input_ids": f"int32 [1,T], 1<=T<={cfg.context_length}",
                      "logits": f"float32 [1,T,{cfg.vocab_size}]; full vocabulary; no softmax"},
        "precision_policy": "FP32 parameters and compute; explicit GQA causal attention.",
        "conversion_source_sha256": file_sha(Path(__file__)),
    })


class CoreMLStatelessForward:
    def __init__(self, directory, config: LoopArch2Config, compute_units: str = "CPU_ONLY"):
        ct = coremltools()
        self.config = config
        self.model = ct.models.MLModel(str(Path(directory) / "model.mlpackage"), compute_units=getattr(ct.ComputeUnit, compute_units))

    def __call__(self, inputs: torch.Tensor):
        ids = inputs.detach().cpu().numpy()
        outs = []
        for row in ids:
            logits = np.array(self.model.predict({"input_ids": row[None].astype(np.int32)})["logits"], dtype=np.float32, copy=True)
            outs.append(torch.from_numpy(logits))
        return torch.cat(outs)


def align_stateless(bundle, package, reference, output):
    package, output = Path(package), Path(output)
    if output.exists():
        raise ValueError(f"Alignment output exists: {output}")
    manifest = verify_package(package, STATELESS_FORMAT)
    lm = BundleLMLoop(bundle)
    if manifest["bundle"]["bundle_manifest_sha256"] != lm.metadata["bundle_manifest_sha256"]:
        raise ValueError("Stateless package belongs to another bundle.")
    info, arrays = read_reference(reference, lm)
    fwd = CoreMLStatelessForward(package, lm.model.config)
    errors, actuals = [], {}
    for name, case in info["cases"].items():
        ids = arrays[name + "_input_ids"]
        actual = fwd(torch.from_numpy(ids.copy()).long()).numpy()
        actuals[name] = actual
        valid = case["valid_prefix"]
        expected = arrays[name + "_logits"]
        err = error_distribution(expected[:, :valid], actual[:, :valid])
        err.update(id=name, length=case["length"], valid_prefix=valid,
                   last_top1_equal=int(actual[0, valid - 1].argmax()) == int(expected[0, valid - 1].argmax()))
        errors.append(err)
    short_len = info["cases"]["short"]["valid_prefix"]
    invariants = {
        name: numeric_error(actuals["short"], actuals[name][:, :short_len], TOLERANCE, TOLERANCE)
        for name in ("right_pad", "changed_future")
    }
    passed = all(item["outside_tolerance"] == 0 for item in [*errors, *invariants.values()])
    report = {
        "format": STATELESS_ALIGNMENT_FORMAT,
        "passed": passed,
        "model": {**lm.metadata, "precision": manifest["kind"], "coreml_manifest_sha256": file_sha(package / "manifest.json")},
        "coreml_manifest_sha256": file_sha(package / "manifest.json"),
        "reference": info,
        "tolerances": {"atol": TOLERANCE, "rtol": TOLERANCE},
        "summary": summarize_errors(errors),
        "logits": errors,
        "invariants": invariants,
    }
    fresh_directory(output)
    write_json(output / "alignment.json", report)
    return report


def compress_stateless(source, output, alignment):
    ct = coremltools()
    source, output, alignment = map(Path, (source, output, alignment))
    if output.exists():
        raise ValueError(f"Output exists: {output}")
    original = verify_package(source, STATELESS_FORMAT)
    gate = read_json(alignment)
    if (original["kind"] != "fp32" or gate.get("format") != STATELESS_ALIGNMENT_FORMAT or not gate.get("passed")
            or gate.get("coreml_manifest_sha256") != file_sha(source / "manifest.json")):
        raise ValueError("Passed FP32 stateless alignment required before INT8 compression.")
    from coremltools.optimize import coreml as opt
    model = ct.models.MLModel(str(source / "model.mlpackage"), skip_model_load=True)
    optimization, selection = loop_parameter_selection(opt, model)
    result = opt.linear_quantize_weights(model, config=optimization)
    if not any(name.startswith("constexpr_") for name in inspect_spec(result)["operations"]):
        raise ValueError("No compressed weights found.")
    carried = {k: original[k] for k in ("minimum_ios", "bundle", "compute_units", "interface")}
    _finish_package(output, result, STATELESS_FORMAT, {
        **carried,
        "kind": "int8-b32_fp32_compute",
        "recipe": DEPLOYED_RECIPE,
        "source_manifest_sha256": file_sha(source / "manifest.json"),
        "fp32_alignment_sha256": file_sha(alignment),
        "compression": selection,
        "precision_policy": "INT8 (block32 with per_channel fallback for rank-16 LoRA), FP32 compute.",
        "conversion_source_sha256": file_sha(Path(__file__)),
    })


def convert_kv(bundle, output, function: str, variant: str):
    ct = coremltools()
    output = Path(output)
    if output.exists():
        raise ValueError(f"Output exists: {output}")
    if function not in FUNCTIONS or variant not in VARIANTS:
        raise ValueError((function, variant))
    spec = VARIANTS[variant]
    kv = np.float16 if spec["kv"] == "fp16" else np.float32
    lm = BundleLMLoop(bundle)
    shape = KVShape.from_model(lm.model)
    b = ct.RangeDim(1, MAX_BATCH, MAX_BATCH)
    t = ct.RangeDim(1, shape.context, {"score": 8, "prefix": 16}.get(function, 1))
    s = ct.RangeDim(1, shape.context, 8)
    p = ct.RangeDim(1, shape.context, 32)
    tensor = lambda name, shp, dtype=np.float32: ct.TensorType(name=name, shape=shp, dtype=dtype)
    prefix = [
        tensor("prefix_length", (1,), np.int32),
        tensor("prefix_key", (shape.layers, 1, shape.kv_heads, p, shape.head_dim), kv),
        tensor("prefix_value", (shape.layers, 1, shape.kv_heads, p, shape.head_dim), kv),
    ]
    if function == "prefix":
        inputs = [tensor("input_ids", (1, t), np.int32)] + prefix
        outputs = [("new_key", kv), ("new_value", kv)]
    elif function == "score":
        inputs = [tensor("input_ids", (b, t), np.int32), tensor("targets", (b, t), np.int32)] + prefix
        outputs = [("target_logprobs", np.float32)]
    else:
        inputs = [
            tensor("input_ids", (b, t), np.int32),
            tensor("position", (b,), np.int32),
            tensor("key_cache", (shape.layers, b, shape.kv_heads, s, shape.head_dim), kv),
            tensor("value_cache", (shape.layers, b, shape.kv_heads, s, shape.head_dim), kv),
        ] + prefix
        if function == "scored":
            inputs.append(ct.TensorType(name="allowed", shape=(ct.RangeDim(1, MAX_ALLOWED, 160),), dtype=np.int32))
            outputs = [("logsumexp", np.float32), ("allowed_logits", np.float32), ("new_key", kv), ("new_value", kv)]
        else:
            outputs = [("logits", np.float32), ("new_key", kv), ("new_value", kv)]
    model = ct.convert(
        trace_kv(lm.model, function),
        source="pytorch",
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32,
        inputs=inputs,
        outputs=[ct.TensorType(name=n, dtype=d) for n, d in outputs],
        skip_model_load=True,
    )
    model.short_description = f"{lm.metadata['release_name']} ({lm.metadata.get('arm')}) KV v4 ({function}, {variant})."
    model.user_defined_metadata["bundle_manifest_sha256"] = lm.metadata["bundle_manifest_sha256"]
    _finish_package(output, model, KV_FORMAT, {
        "kind": "source",
        "variant": {"name": variant, **spec},
        "minimum_ios": 18,
        "bundle": lm.metadata,
        "function": function,
        "batch_range": [1, 1 if function == "prefix" else MAX_BATCH],
        "compute_units": "CPU_ONLY",
        "kv_shape": [shape.layers, shape.kv_heads, shape.head_dim],
        "precision_policy": f"KV I/O {spec['kv']}; compute {spec['compute']}",
        "conversion_source_sha256": file_sha(Path(__file__)),
    })


def merge_kv(packages: dict[str, Path], output: Path):
    ct = coremltools()
    output = Path(output)
    if output.exists():
        raise ValueError(f"Merge output exists: {output}")
    manifests = {f: verify_package(Path(p), KV_FORMAT) for f, p in packages.items()}
    first = next(iter(manifests.values()))
    for f, m in manifests.items():
        if m["function"] != f or m["bundle"]["bundle_manifest_sha256"] != first["bundle"]["bundle_manifest_sha256"] or m["kind"] != first["kind"]:
            raise ValueError(f"Incompatible package for function {f}")
    output.mkdir(parents=True)
    desc = ct.utils.MultiFunctionDescriptor()
    for f, p in packages.items():
        desc.add_function(str(Path(p) / "model.mlpackage"), src_function_name="main", target_function_name=f)
    desc.default_function_name = "scored" if "scored" in packages else next(iter(packages))
    ct.utils.save_multifunction(desc, str(output / "model.mlpackage"))
    files = v2.inventory(output / "model.mlpackage")
    separate_bytes = sum(m["package_bytes"] for m in manifests.values())
    separate_weight_bins = sum(m.get("weight_bin_bytes", 0) for m in manifests.values())
    merged_weight_bins = weight_bin_bytes(output)
    write_json(output / "manifest.json", {
        "format": KV_MERGED_FORMAT,
        "status": "complete",
        "architecture": ARCHITECTURE,
        "release_name": first["bundle"]["release_name"],
        "arm": first["bundle"].get("arm"),
        "kind": first["kind"],
        "variant": first["variant"],
        "bundle": first["bundle"],
        "minimum_ios": 18,
        "compute_units": "CPU_ONLY",
        "batch_range": [1, MAX_BATCH],
        "kv_shape": first["kv_shape"],
        "functions": {
            f: {"source_manifest_sha256": file_sha(Path(packages[f]) / "manifest.json"), "batch_range": m["batch_range"]}
            for f, m in manifests.items()
        },
        **({"recipe": first["recipe"]} if "recipe" in first else {}),
        "default_function": desc.default_function_name,
        "loading": "MLModelConfiguration.functionName = \"logits\" | \"scored\" | \"score\" | \"prefix\" (iOS 18)",
        "package_files": files,
        "package_bytes": sum(e["bytes"] for e in files.values()),
        "separate_package_bytes": separate_bytes,
        "weight_bin_bytes": merged_weight_bins,
        "separate_weight_bin_bytes": separate_weight_bins,
        "conversion_source_sha256": file_sha(Path(__file__)),
    })


def compress_kv(source: Path, output: Path, alignment: Path):
    ct = coremltools()
    source, output, alignment = map(Path, (source, output, alignment))
    if output.exists():
        raise ValueError(f"Output exists: {output}")
    original = verify_package(source, KV_FORMAT)
    gate = read_json(alignment)
    sources = gate.get("source_manifests", {})
    if (original["kind"] != "source" or gate.get("format") != KV_ALIGNMENT_FORMAT or not gate.get("passed")
            or sources.get(original["function"]) != file_sha(source / "manifest.json")):
        raise ValueError("Passed alignment of the merged source KV package is required before INT8 compression.")
    from coremltools.optimize import coreml as opt
    model = ct.models.MLModel(str(source / "model.mlpackage"), skip_model_load=True)
    optimization, selection = loop_parameter_selection(opt, model)
    result = opt.linear_quantize_weights(model, config=optimization)
    if not any(name.startswith("constexpr_") for name in inspect_spec(result)["operations"]):
        raise ValueError("No compressed weights found.")
    carried = {k: original[k] for k in ("variant", "minimum_ios", "bundle", "function", "batch_range", "compute_units", "kv_shape")}
    _finish_package(output, result, KV_FORMAT, {
        **carried,
        "kind": f"int8-b32_{original['variant']['compute']}_compute",
        "recipe": DEPLOYED_RECIPE,
        "source_manifest_sha256": file_sha(source / "manifest.json"),
        "source_alignment_sha256": file_sha(alignment),
        "compression": selection,
        "precision_policy": f"INT8 block32/LoRA-per-channel weights; KV I/O {original['variant']['kv']}; compute {original['variant']['compute']}.",
        "conversion_source_sha256": file_sha(Path(__file__)),
    })


def align_kv(package: Path, bundle: Path, output: Path, stateless: Path | None = None):
    package, bundle, output = map(Path, (package, bundle, output))
    if output.exists():
        raise ValueError(f"Alignment output exists: {output}")
    manifest = verify_merged_kv(package)
    lm = BundleLMLoop(bundle)
    if manifest["bundle"]["bundle_manifest_sha256"] != lm.metadata["bundle_manifest_sha256"]:
        raise ValueError("KV package belongs to another bundle.")
    if stateless is not None:
        st_manifest = verify_package(stateless, STATELESS_FORMAT)
        fwd = CoreMLStatelessForward(stateless, lm.model.config)
        reference = lambda ids: fwd(torch.as_tensor(np.asarray(ids)).long()).numpy()
        ref_name = f"stateless Core ML {st_manifest['kind']} ({stateless.name})"
    else:
        reference = TorchReference(lm.model.float().eval())
        ref_name = "PyTorch FP32 full forward (bundle)"
    runner = CoreMLRunnerLoop(package)
    variant = manifest["variant"]["name"]
    checks = run_checks(reference, runner, tuple(manifest["functions"]), variant=variant, strict=False)
    passed = bool(checks) and all(c["rows_outside_tolerance"] == 0 for c in checks)
    report = {
        "format": KV_ALIGNMENT_FORMAT,
        "passed": passed,
        "reference": ref_name,
        "coreml_manifest_sha256": file_sha(package / "manifest.json"),
        "package": package.name,
        "arm": manifest.get("arm"),
        "variant": manifest["variant"],
        "kind": manifest["kind"],
        "source_manifests": {f: e["source_manifest_sha256"] for f, e in manifest["functions"].items()},
        "tolerance": {"atol": manifest["variant"]["tolerance"], "rtol": manifest["variant"]["tolerance"],
                      "per_sum": manifest["variant"]["sum_tolerance"]},
        "checks": checks,
        "conversion_source_sha256": file_sha(Path(__file__)),
    }
    fresh_directory(output)
    write_json(output / "alignment.json", report)
    return report
