"""vimeml-zh-v3-20m Core ML deployment library: bundle, FP32 references, stateless & kvbatch-v5 graphs.

Supports `ZhV3Decoder` hybrid ShortConv + MQA (+ optional QKV short conv, cross-layer KV sharing,
decoupled d_emb) models while keeping the exact numerical contract of `ZhV3Decoder.forward`,
`prefill_state`, and `decode_state`.

`kvbatch-v5` extends `kvbatch-v4`'s 4-function multifunction interface (`logits`, `scored`, `score`,
`prefix`) with rolling depthwise-conv tail buffers:
  Shared prefix inputs:
    prefix_length   int32 [1]
    prefix_key      (L_kv, 1, KV, P, D)
    prefix_value    (L_kv, 1, KV, P, D)
    prefix_conv     (L_conv, 1, W_c, d_model)    right-aligned last W_c frames of ShortConv v
    prefix_qkv      (L_attn, 1, W_q, qkv_width)  optional (only when qkv_conv_kernel > 1)
  Private step inputs (`logits`, `scored`):
    input_ids       int32 [B, T]
    position        int32 [B]
    key_cache       (L_kv, B, KV, S, D)
    value_cache     (L_kv, B, KV, S, D)
    conv_cache      (L_conv, B, W_c, d_model)
    qkv_cache       (L_attn, B, W_q, qkv_width)  optional (only when qkv_conv_kernel > 1)
    allowed         int32 [K]                    `scored` only
  Outputs:
    prefix: new_key, new_value, new_conv[, new_qkv]
    score:  target_logprobs [B, T]
    logits: logits [B, V], new_key, new_value, new_conv[, new_qkv]
    scored: logsumexp [B], allowed_logits [B, K], new_key, new_value, new_conv[, new_qkv]
"""
from __future__ import annotations

from dataclasses import asdict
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
from vimeml.training.model_zh_v3 import (
    ARCHITECTURE,
    FORMAT as CHECKPOINT_FORMAT,
    ZhV3AttentionBlock,
    ZhV3Config,
    ZhV3Decoder,
    apply_rope,
)

RELEASE_PREFIX = "vimeml-zh-v3-20m"
BUNDLE_FORMAT = "vimeml_inference_bundle_zh_v3_v1"
STATELESS_FORMAT = "vimeml_coreml_zh_v3_stateless_v1"
STATELESS_ALIGNMENT_FORMAT = "vimeml_alignment_zh_v3_v1"
KV_FORMAT = "vimeml_coreml_zh_v3_kv_batch_v5"
KV_MERGED_FORMAT = "vimeml_coreml_zh_v3_kv_batch_v5_merged"
KV_ALIGNMENT_FORMAT = "vimeml_kv_batch_alignment_zh_v3_v5"
REFERENCE_FORMAT = "vimeml_zh_v3_mac_preparation_reference_v1"

SPECIAL = {"pad": 0, "unk": 1, "bos": 2, "eos": 3}
DEFAULT_TOK_SHA = "68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a"
DEPLOYED_RECIPE = "int8-b32"
WEIGHT_THRESHOLD = 2048
FUNCTIONS = ("logits", "scored", "score", "prefix")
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


# ---- Shape contract -------------------------------------------------------------------------------

class V3StateShape:
    """State tensor geometry and exact I/O names for a ZhV3Decoder `kvbatch-v5` graph."""

    def __init__(
        self,
        *,
        kv_layers: int,
        kv_heads: int,
        head_dim: int,
        conv_layers: int,
        conv_window: int,
        d_model: int,
        has_qkv_conv: bool,
        attn_layers: int,
        qkv_window: int,
        qkv_width: int,
        vocab: int,
        context: int,
    ):
        self.kv_layers = int(kv_layers)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.conv_layers = int(conv_layers)
        self.conv_window = int(conv_window)
        self.d_model = int(d_model)
        self.has_qkv_conv = bool(has_qkv_conv)
        self.attn_layers = int(attn_layers)
        self.qkv_window = int(qkv_window)
        self.qkv_width = int(qkv_width)
        self.vocab = int(vocab)
        self.context = int(context)
        # Aliases matching loop_arch2_coreml / coreml_loop20m naming where helpful
        self.layers = self.kv_layers

    @classmethod
    def from_config(cls, cfg: ZhV3Config) -> "V3StateShape":
        kinds = cfg.resolved_kinds
        conv_layers = sum(1 for k in kinds if k == "conv")
        attn_layers = sum(1 for k in kinds if k == "attn")
        has_qkv = cfg.qkv_conv_kernel > 1
        return cls(
            kv_layers=cfg.kv_cache_layers,
            kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            conv_layers=conv_layers,
            conv_window=max(1, cfg.conv_kernel - 1) if conv_layers > 0 else 0,
            d_model=cfg.d_model,
            has_qkv_conv=has_qkv,
            attn_layers=attn_layers,
            qkv_window=(cfg.qkv_conv_kernel - 1) if has_qkv else 0,
            qkv_width=cfg.n_heads * cfg.head_dim + 2 * cfg.n_kv_heads * cfg.head_dim,
            vocab=cfg.vocab_size,
            context=cfg.context_length,
        )

    @classmethod
    def from_model(cls, model: ZhV3Decoder) -> "V3StateShape":
        return cls.from_config(model.config)

    @classmethod
    def from_manifest(cls, manifest: dict) -> "V3StateShape":
        if "v3_state_shape" in manifest:
            return cls(**manifest["v3_state_shape"])
        b = manifest["bundle"]
        if "v3_state_shape" in b:
            return cls(**b["v3_state_shape"])
        return cls.from_config(ZhV3Config(**b["model"]))

    def to_dict(self) -> dict:
        return {
            "kv_layers": self.kv_layers,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "conv_layers": self.conv_layers,
            "conv_window": self.conv_window,
            "d_model": self.d_model,
            "has_qkv_conv": self.has_qkv_conv,
            "attn_layers": self.attn_layers,
            "qkv_window": self.qkv_window,
            "qkv_width": self.qkv_width,
            "vocab": self.vocab,
            "context": self.context,
        }

    @property
    def shared_prefix_inputs(self) -> tuple[str, ...]:
        base = ("prefix_length", "prefix_key", "prefix_value")
        if self.conv_layers > 0:
            base = base + ("prefix_conv",)
        if self.has_qkv_conv:
            base = base + ("prefix_qkv",)
        return base

    @property
    def private_step_inputs(self) -> tuple[str, ...]:
        base = ("input_ids", "position", "key_cache", "value_cache")
        if self.conv_layers > 0:
            base = base + ("conv_cache",)
        if self.has_qkv_conv:
            base = base + ("qkv_cache",)
        return base

    def input_names(self, function: str) -> tuple[str, ...]:
        if function == "prefix":
            return ("input_ids",) + self.shared_prefix_inputs
        if function == "score":
            return ("input_ids", "targets") + self.shared_prefix_inputs
        if function == "logits":
            return self.private_step_inputs + self.shared_prefix_inputs
        if function == "scored":
            return self.private_step_inputs + self.shared_prefix_inputs + ("allowed",)
        raise ValueError(f"Unknown function: {function}")

    @property
    def state_input_names(self) -> tuple[str, ...]:
        names = ("key_cache", "value_cache", "prefix_key", "prefix_value")
        if self.conv_layers > 0:
            names = names + ("conv_cache", "prefix_conv")
        if self.has_qkv_conv:
            names = names + ("qkv_cache", "prefix_qkv")
        return names

    @property
    def state_output_names(self) -> tuple[str, ...]:
        names = ("new_key", "new_value")
        if self.conv_layers > 0:
            names = names + ("new_conv",)
        if self.has_qkv_conv:
            names = names + ("new_qkv",)
        return names


# ---- Checkpoint loading & stripped FP32 bundle ----------------------------------------------------

def _resolve_model_config(saved: dict) -> tuple[dict, dict]:
    cfg_dict = dict(saved["model_config"])
    state = dict(saved["model"])
    has_mtp_keys = any(k.startswith("mtp.") for k in state)
    if not has_mtp_keys and cfg_dict.get("mtp_weight", 0.0) != 0.0:
        cfg_dict["mtp_weight"] = 0.0
    if "lm_head.weight" not in state and "token_embedding.weight" in state:
        state["lm_head.weight"] = state["token_embedding.weight"]
    return cfg_dict, state


def load_v3_checkpoint(checkpoint, tokenizer, device: str = "cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("format") != CHECKPOINT_FORMAT or saved.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Expected a {CHECKPOINT_FORMAT} ({ARCHITECTURE}) checkpoint, got {saved.get('format')}/{saved.get('architecture')}")
    tok_sha = file_sha(tokenizer)
    identity = saved.get("tokenizer_identity") or {}
    expected_tok_sha = identity.get("tokenizer_model_sha256") or identity.get("tokenizer_sha256") or DEFAULT_TOK_SHA
    if tok_sha != expected_tok_sha:
        raise ValueError(f"Tokenizer SHA256 mismatch: got {tok_sha}, expected {expected_tok_sha}")
    if "special_ids" in identity:
        for k, v in SPECIAL.items():
            if identity["special_ids"].get(k) != v:
                raise ValueError(f"Special ID mismatch for {k}: {identity['special_ids']}")
    cfg_dict, state = _resolve_model_config(saved)
    model = ZhV3Decoder(ZhV3Config(**cfg_dict))
    model.load_state_dict(state, strict=True)
    if not torch.equal(model.lm_head.weight, model.token_embedding.weight):
        raise ValueError("Expected tied embedding and lm_head weights")
    model.to(device).eval()
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer))
    if any(getattr(processor, f"{k}_id")() != v for k, v in SPECIAL.items()):
        raise ValueError("Tokenizer special IDs disagree with contract")
    meta = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha(checkpoint),
        "step": saved.get("step"),
        "arm": (saved.get("config") or {}).get("arm"),
        "posttraining": (saved.get("posttraining") or {}).get("stage"),
        "tokenizer_model_sha256": tok_sha,
    }
    return model, processor, meta


def _strip_abs_paths(value):
    if isinstance(value, str):
        for marker in ("artifacts/", "outputs/", "configs/", "runs/"):
            idx = value.find(marker)
            if idx > 0 and value.startswith("/"):
                return value[idx:]
        return value
    if isinstance(value, dict):
        return {k: _strip_abs_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_abs_paths(v) for v in value]
    return value


def export_bundle(checkpoint, tokenizer_dir, output, release_name: str, arm: str | None = None):
    """Strip optimizer state, MTP head, and duplicate lm_head into a self-contained FP32 bundle."""
    checkpoint, tokenizer_dir, output = map(Path, (checkpoint, tokenizer_dir, output))
    if output.exists():
        raise ValueError(f"Bundle output already exists: {output}")
    tok_path = tokenizer_dir / "tokenizer.model"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, _, meta = load_v3_checkpoint(checkpoint, tok_path, "cpu")
    deployed_state, deployed_cfg = model.export_deployed_state_dict()
    if any(not torch.isfinite(t).all() for t in deployed_state.values()):
        raise ValueError("Nonfinite learned weight in deployed state dict.")
    if any(k.startswith("mtp.") for k in deployed_state):
        raise ValueError("MTP weights must be stripped from deployed bundle.")
    if not torch.equal(deployed_state["lm_head.weight"], deployed_state["token_embedding.weight"]):
        raise ValueError("Expected identical tied embedding/head tensors.")
    weights = {
        name: value.detach().cpu().float().contiguous()
        for name, value in deployed_state.items()
        if name != "lm_head.weight"
    }
    deployed_model = ZhV3Decoder(ZhV3Config(**deployed_cfg)).eval()
    shape = V3StateShape.from_model(deployed_model)
    cfg = deployed_model.config
    cache_shape = [shape.kv_layers, 1, shape.kv_heads, cfg.context_length, shape.head_dim]

    fresh_directory(output)
    torch.save(weights, output / "weights.pt")
    write_json(output / "config.json", asdict(cfg))
    shutil.copyfile(tok_path, output / "tokenizer.model")
    identity = saved.get("tokenizer_identity") or {"tokenizer_model_sha256": meta["tokenizer_model_sha256"], "special_ids": dict(SPECIAL)}
    result = {
        "format": BUNDLE_FORMAT,
        "status": "complete",
        "architecture": ARCHITECTURE,
        "release_name": release_name,
        "arm": arm or meta.get("arm"),
        "precision": "fp32",
        "parameter_count": deployed_model.deployed_parameter_count(),
        "vocab_size": cfg.vocab_size,
        "context_length": cfg.context_length,
        "d_model": cfg.d_model,
        "d_emb": cfg.d_emb,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "n_layers": cfg.n_layers,
        "layer_kinds": list(cfg.resolved_kinds),
        "kv_sources": list(cfg.resolved_kv_sources),
        "conv_kernel": cfg.conv_kernel,
        "qkv_conv_kernel": cfg.qkv_conv_kernel,
        "kv_cache_layers": shape.kv_layers,
        "conv_layers": shape.conv_layers,
        "cache_shape": cache_shape,
        "v3_state_shape": shape.to_dict(),
        "special_ids": dict(SPECIAL),
        "reserved_ids": identity.get("reserved_ids", {}),
        "source_checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "checkpoint_step": saved.get("step"),
        "posttraining": _strip_abs_paths(saved.get("posttraining")),
        "training_signatures": saved.get("signatures"),
        "tokenizer_identity": identity,
        "tied_lm_head": True,
        "files": v2.inventory(output, hashes=True),
        "environment": environment(),
        "policy": "Unique FP32 deployed inference weights (MTP stripped, tied lm_head stored once); no optimizer/RNG.",
    }
    write_json(output / "manifest.json", result)
    return result


def verify_bundle(path, hashes: bool = True) -> dict:
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if (manifest.get("format") != BUNDLE_FORMAT or manifest.get("status") != "complete"
            or manifest.get("architecture") != ARCHITECTURE or not manifest.get("tied_lm_head")):
        raise ValueError(f"Unsupported/incomplete ZhV3 bundle: {path}")
    if set(manifest["files"]) != {"weights.pt", "config.json", "tokenizer.model"}:
        raise ValueError("Unexpected inference file list.")
    for name, entry in manifest["files"].items():
        fp = path / name
        if fp.stat().st_size != entry["bytes"] or (hashes and file_sha(fp) != entry["sha256"]):
            raise ValueError(f"Bundle checksum mismatch: {name}")
    return manifest


class BundleLMZhV3:
    """PyTorch CPU FP32 model loaded from a stripped ZhV3 bundle."""

    def __init__(self, path):
        path = Path(path)
        manifest = verify_bundle(path, hashes=False)
        self.manifest = manifest
        self.processor = spm.SentencePieceProcessor(model_file=str(path / "tokenizer.model"))
        self.special = {name: getattr(self.processor, f"{name}_id")() for name in ("pad", "unk", "bos", "eos")}
        cfg = ZhV3Config(**read_json(path / "config.json"))
        self.model = ZhV3Decoder(cfg).eval()
        state = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        if "lm_head.weight" in state:
            raise ValueError("Shared embedding must be stored only once.")
        loaded = self.model.load_state_dict(state, strict=False)
        if loaded.missing_keys != ["lm_head.weight"] or loaded.unexpected_keys:
            raise ValueError(f"Unexpected inference weights: {loaded}")
        if (self.special != manifest["special_ids"] or self.special != SPECIAL
                or self.processor.vocab_size() != cfg.vocab_size
                or self.model.deployed_parameter_count() != manifest["parameter_count"]):
            raise ValueError("Bundle model/tokenizer contract mismatch.")
        self.shape = V3StateShape.from_model(self.model)
        self.metadata = {
            "architecture": ARCHITECTURE,
            "release_name": manifest["release_name"],
            "arm": manifest.get("arm"),
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "checkpoint_step": manifest["checkpoint_step"],
            "tokenizer_sha256": manifest["files"]["tokenizer.model"]["sha256"],
            "bundle_manifest_sha256": file_sha(path / "manifest.json"),
            "model": self.model.configuration(),
            "kv_cache_layers": self.shape.kv_layers,
            "conv_layers": self.shape.conv_layers,
            "n_kv_heads": cfg.n_kv_heads,
            "n_heads": cfg.n_heads,
            "head_dim": cfg.head_dim,
            "d_model": cfg.d_model,
            "d_emb": cfg.d_emb,
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "v3_state_shape": self.shape.to_dict(),
            "precision": "fp32",
            "device": "cpu",
            "environment": environment(),
        }


class V3TorchBackend:
    """Lightweight `zh_search` / `TrajectoryDecoder` backend over `ZhV3Decoder` (no tracked edits)."""

    def __init__(self, model: ZhV3Decoder, device: str = "cpu"):
        self.model = model.to(device).float().eval()
        self.device = device
        self.calls = 0
        self.rows = 0

    @torch.inference_mode()
    def prefill(self, ids):
        return self.model.prefill_state(list(ids))

    @torch.inference_mode()
    def decode(self, tokens, states):
        logits, new = self.model.decode_state(tokens, states)
        self.calls += 1
        self.rows += len(states)
        return logits, new


# ---- Core ML-traceable explicit graphs ------------------------------------------------------------

def _shift_dw_conv(x: torch.Tensor, prev_tail: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose-free unrolled causal depthwise 1D conv with rolling tail.

    x:         [B, T, C] (T >= 1)
    prev_tail: [B, W, C] (W = K - 1 >= 1)
    weight:    [C, 1, K]
    Returns (out [B, T, C], next_tail [B, W, C]).
    """
    w = weight.shape[-1] - 1
    cat = torch.cat([prev_tail, x], dim=1)
    out = cat[:, 0:-w, :] * weight[:, 0, 0].view(1, 1, -1)
    for k in range(1, w):
        out = out + cat[:, k:k - w, :] * weight[:, 0, k].view(1, 1, -1)
    out = out + cat[:, w:, :] * weight[:, 0, w].view(1, 1, -1)
    return out, cat[:, -w:, :]


def _gqa_scores(query, key_t, heads, kv_heads, q_len):
    batch, _, _, head_dim = query.shape
    group = heads // kv_heads
    q_grp = query.reshape(batch, kv_heads, group * q_len, head_dim)
    scores = torch.matmul(q_grp, key_t)
    return scores.reshape(batch, heads, q_len, scores.shape[-1])


def _gqa_attend(weights, value, heads, kv_heads, q_len):
    batch, _, _, k_len = weights.shape
    group = heads // kv_heads
    head_dim = value.shape[-1]
    w_grp = weights.reshape(batch, kv_heads, group * q_len, k_len)
    out = torch.matmul(w_grp, value)
    return out.reshape(batch, heads, q_len, head_dim)


def _apply_rope_2d(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    return apply_rope(x, positions, inv_freq)


class V3StatelessGraph(nn.Module):
    """Explicit causal attention + unrolled depthwise conv stateless graph for ZhV3Decoder."""

    def __init__(self, model: ZhV3Decoder):
        super().__init__()
        self.model = model.eval()
        cfg = model.config
        self.heads = cfg.n_heads
        self.kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_width = cfg.n_heads * cfg.head_dim
        self.kv_width = cfg.n_kv_heads * cfg.head_dim

    def forward(self, input_ids):
        batch, length = input_ids.shape
        device = input_ids.device
        steps = torch.arange(length, dtype=torch.int32, device=device)
        positions = steps[None, :]
        hidden = self.model._embed_at(input_ids.long(), positions.long())
        zeros_b = hidden[:, :1, :1] * 0.0
        causal = (steps[None, :] > steps[:, None]).to(hidden.dtype)[None, None] * MASKED
        written_keys: list[torch.Tensor] = []
        written_values: list[torch.Tensor] = []
        layer_to_kv: dict[int, int] = {}

        for i, block in enumerate(self.model.blocks):
            if isinstance(block, ZhV3AttentionBlock):
                normed = block.attn_norm(hidden)
                q_raw, k_raw, v_raw = block._project_raw_qkv(normed)
                if block.q_conv is not None:
                    wq = block.q_conv.weight.shape[-1] - 1
                    pq = torch.zeros((1, wq, self.q_width), dtype=hidden.dtype, device=device) + zeros_b
                    q_raw, _ = _shift_dw_conv(q_raw, pq, block.q_conv.weight)
                q = q_raw.view(batch, length, self.heads, self.head_dim)
                if block.query_norm is not None:
                    q = block.query_norm(q)
                q = q.transpose(1, 2)
                if block.owns_kv:
                    if block.k_conv is not None:
                        wk = block.k_conv.weight.shape[-1] - 1
                        pkv = torch.zeros((1, wk, self.kv_width), dtype=hidden.dtype, device=device) + zeros_b
                        k_raw, _ = _shift_dw_conv(k_raw, pkv, block.k_conv.weight)
                        v_raw, _ = _shift_dw_conv(v_raw, pkv, block.v_conv.weight)
                    k = k_raw.view(batch, length, self.kv_heads, self.head_dim)
                    if block.key_norm is not None:
                        k = block.key_norm(k)
                    k = k.transpose(1, 2)
                    v = v_raw.view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
                    if block.use_rope:
                        q = _apply_rope_2d(q, positions, self.model.inv_freq).to(v.dtype)
                        k = _apply_rope_2d(k, positions, self.model.inv_freq).to(v.dtype)
                    else:
                        q = q.to(v.dtype)
                        k = k.to(v.dtype)
                    layer_to_kv[i] = len(written_keys)
                    written_keys.append(k)
                    written_values.append(v)
                else:
                    src = layer_to_kv[block.kv_source]
                    k, v = written_keys[src], written_values[src]
                    q = _apply_rope_2d(q, positions, self.model.inv_freq).to(v.dtype) if block.use_rope else q.to(v.dtype)
                scores = _gqa_scores(q, k.transpose(-2, -1), self.heads, self.kv_heads, length) * self.scale + causal
                attended = _gqa_attend(torch.softmax(scores, dim=-1), v, self.heads, self.kv_heads, length)
                out = attended.transpose(1, 2).reshape(batch, length, self.q_width)
                hidden = hidden + block.projection(out)
                hidden = hidden + block.ffn(block.ffn_norm(hidden))
            else:
                normed = block.mixer_norm(hidden)
                u, v = block.in_proj(normed).chunk(2, dim=-1)
                wc = block.dw_conv.weight.shape[-1] - 1
                pv = torch.zeros((1, wc, v.shape[-1]), dtype=hidden.dtype, device=device) + zeros_b
                v_conv, _ = _shift_dw_conv(v, pv, block.dw_conv.weight)
                hidden = hidden + block.out_proj(torch.nn.functional.silu(u) * v_conv)
                hidden = hidden + block.ffn(block.ffn_norm(hidden))
        return self.model.logits_from_head_in(self.model._project_head_in(hidden, fast=False))


def _mask_prefix_conv(prefix_conv: torch.Tensor, prefix_length: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Zero out invalid left frames in right-aligned prefix conv buffer `[L, 1, W, C]`."""
    w = prefix_conv.shape[2]
    w_idx = torch.arange(w, dtype=torch.int32, device=prefix_conv.device)
    valid = (w_idx >= (w - prefix_length)).to(dtype)
    return prefix_conv.to(dtype) * valid[None, None, :, None]


def _layers_v3(
    model: ZhV3Decoder,
    input_ids: torch.Tensor,
    start: torch.Tensor,
    prefix_length: torch.Tensor,
    prefix_key: torch.Tensor,
    prefix_value: torch.Tensor,
    prefix_conv: torch.Tensor | None,
    prefix_qkv: torch.Tensor | None,
    private_position: torch.Tensor | None,
    key_cache: torch.Tensor | None,
    value_cache: torch.Tensor | None,
    conv_cache: torch.Tensor | None,
    qkv_cache: torch.Tensor | None,
):
    """Explicit ZhV3Decoder forward over shared prefix + optional private row caches + new tokens."""
    cfg = model.config
    heads, kv_heads, head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    scale = 1.0 / math.sqrt(head_dim)
    batch, tokens = input_ids.shape
    device = input_ids.device

    steps = torch.arange(tokens, dtype=torch.int32, device=device)
    positions = start[:, None] + steps[None, :]
    hidden = model._embed_at(input_ids.long(), positions.long())
    zeros_b = hidden[:, :1, :1] * 0.0

    p_index = torch.arange(prefix_key.shape[3], dtype=torch.int32, device=device)
    prefix_mask = (p_index >= prefix_length).to(hidden.dtype)[None, None, None, :] * MASKED
    causal = (steps[None, :] > steps[:, None]).to(hidden.dtype)[None, None] * MASKED

    has_priv_mode = private_position is not None
    if has_priv_mode:
        s_index = torch.arange(key_cache.shape[3], dtype=torch.int32, device=device)
        cache_mask = (s_index[None, :] >= private_position[:, None]).to(hidden.dtype)[:, None, None, :] * MASKED
        has_priv = (private_position > 0).to(hidden.dtype)[:, None, None]
    else:
        cache_mask = None
        has_priv = None

    masked_pc = _mask_prefix_conv(prefix_conv, prefix_length, hidden.dtype) if prefix_conv is not None else None
    masked_pq = _mask_prefix_conv(prefix_qkv, prefix_length, hidden.dtype) if prefix_qkv is not None else None

    written_keys: list[torch.Tensor] = []
    written_values: list[torch.Tensor] = []
    written_convs: list[torch.Tensor] = []
    written_qkvs: list[torch.Tensor] = []
    layer_to_kv: dict[int, int] = {}
    conv_slot = 0
    attn_slot = 0

    for i, block in enumerate(model.blocks):
        if isinstance(block, ZhV3AttentionBlock):
            normed = block.attn_norm(hidden)
            q_raw, k_raw, v_raw = block._project_raw_qkv(normed)
            has_qkv = block.q_conv is not None
            prev_qkv = None
            if has_qkv:
                if has_priv_mode:
                    prev_qkv = qkv_cache[attn_slot].to(hidden.dtype) * has_priv + masked_pq[attn_slot] * (1.0 - has_priv)
                else:
                    prev_qkv = masked_pq[attn_slot] + zeros_b
                q_raw, next_q = _shift_dw_conv(q_raw, prev_qkv[:, :, :q_width], block.q_conv.weight)
            else:
                next_q = None
            q = q_raw.view(batch, tokens, heads, head_dim)
            if block.query_norm is not None:
                q = block.query_norm(q)
            q = q.transpose(1, 2)

            if block.owns_kv:
                kv_slot = len(written_keys)
                layer_to_kv[i] = kv_slot
                if has_qkv:
                    k_raw, next_k = _shift_dw_conv(k_raw, prev_qkv[:, :, q_width:q_width + kv_width], block.k_conv.weight)
                    v_raw, next_v = _shift_dw_conv(v_raw, prev_qkv[:, :, q_width + kv_width:], block.v_conv.weight)
                    written_qkvs.append(torch.cat([next_q, next_k, next_v], dim=-1))
                k = k_raw.view(batch, tokens, kv_heads, head_dim)
                if block.key_norm is not None:
                    k = block.key_norm(k)
                k = k.transpose(1, 2)
                v = v_raw.view(batch, tokens, kv_heads, head_dim).transpose(1, 2)
                if block.use_rope:
                    q = _apply_rope_2d(q, positions, model.inv_freq).to(v.dtype)
                    k = _apply_rope_2d(k, positions, model.inv_freq).to(v.dtype)
                else:
                    q = q.to(v.dtype)
                    k = k.to(v.dtype)
                written_keys.append(k)
                written_values.append(v)
            else:
                kv_slot = layer_to_kv[block.kv_source]
                k, v = written_keys[kv_slot], written_values[kv_slot]
                q = _apply_rope_2d(q, positions, model.inv_freq).to(v.dtype) if block.use_rope else q.to(v.dtype)
                if has_qkv:
                    pad_kv = torch.zeros_like(next_q[:, :, :kv_width])
                    written_qkvs.append(torch.cat([next_q, pad_kv, pad_kv], dim=-1))

            attn_slot += 1
            parts = [
                (_gqa_scores(q, prefix_key[kv_slot].to(hidden.dtype).transpose(-2, -1), heads, kv_heads, tokens) * scale + prefix_mask,
                 prefix_value[kv_slot].to(hidden.dtype)),
                (_gqa_scores(q, k.transpose(-2, -1), heads, kv_heads, tokens) * scale + causal,
                 v),
            ]
            if has_priv_mode:
                parts.append(
                    (_gqa_scores(q, key_cache[kv_slot].to(hidden.dtype).transpose(-2, -1), heads, kv_heads, tokens) * scale + cache_mask,
                     value_cache[kv_slot].to(hidden.dtype))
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
            hidden = hidden + block.projection(attended.transpose(1, 2).reshape(batch, tokens, q_width))
            hidden = hidden + block.ffn(block.ffn_norm(hidden))
        else:
            normed = block.mixer_norm(hidden)
            u, v = block.in_proj(normed).chunk(2, dim=-1)
            if has_priv_mode:
                prev_v = conv_cache[conv_slot].to(hidden.dtype) * has_priv + masked_pc[conv_slot] * (1.0 - has_priv)
            else:
                prev_v = masked_pc[conv_slot] + zeros_b
            v_conv, next_v = _shift_dw_conv(v, prev_v, block.dw_conv.weight)
            written_convs.append(next_v)
            conv_slot += 1
            hidden = hidden + block.out_proj(torch.nn.functional.silu(u) * v_conv)
            hidden = hidden + block.ffn(block.ffn_norm(hidden))

    # Use cat+unsqueeze instead of stack to avoid Core ML BNNS B>1 zeroing on negative slices.
    new_k = torch.cat([k.unsqueeze(0) for k in written_keys], dim=0)
    new_v = torch.cat([v.unsqueeze(0) for v in written_values], dim=0)
    new_c = torch.cat([c.unsqueeze(0) for c in written_convs], dim=0) if written_convs else None
    new_q = torch.cat([q.unsqueeze(0) for q in written_qkvs], dim=0) if written_qkvs else None
    return hidden, new_k, new_v, new_c, new_q


class _V3GraphWrapper(nn.Module):
    """Unified positional-arg wrapper whose exact forward signature matches V3StateShape."""

    def __init__(self, model: ZhV3Decoder, function: str):
        super().__init__()
        self.model = model.eval()
        self.function = function
        self.shape = V3StateShape.from_model(model)

    def _unpack_prefix(self, args: list[torch.Tensor]):
        plen, pk, pv = args[0], args[1], args[2]
        idx = 3
        pc = pq = None
        if self.shape.conv_layers > 0:
            pc = args[idx]
            idx += 1
        if self.shape.has_qkv_conv:
            pq = args[idx]
            idx += 1
        return plen, pk, pv, pc, pq, idx

    def _pack_state_outs(self, nk, nv, nc, nq) -> tuple[torch.Tensor, ...]:
        outs = [nk, nv]
        if nc is not None:
            outs.append(nc)
        if nq is not None:
            outs.append(nq)
        return tuple(outs)

    def forward(self, *args: torch.Tensor):
        if self.function == "prefix":
            ids = args[0]
            plen, pk, pv, pc, pq, _ = self._unpack_prefix(list(args[1:]))
            _, nk, nv, nc, nq = _layers_v3(self.model, ids, plen, plen, pk, pv, pc, pq, None, None, None, None, None)
            return self._pack_state_outs(nk, nv, nc, nq)

        if self.function == "score":
            ids, targets = args[0], args[1]
            plen, pk, pv, pc, pq, _ = self._unpack_prefix(list(args[2:]))
            hidden, _, _, _, _ = _layers_v3(self.model, ids, plen, plen, pk, pv, pc, pq, None, None, None, None, None)
            logits = self.model.logits_from_head_in(self.model._project_head_in(hidden, fast=False))
            picked = torch.gather(logits, 2, targets.long().unsqueeze(-1)).squeeze(-1)
            return picked - torch.logsumexp(logits, -1)

        # logits / scored
        ids, pos, kc, vc = args[0], args[1], args[2], args[3]
        idx = 4
        cc = qc = None
        if self.shape.conv_layers > 0:
            cc = args[idx]
            idx += 1
        if self.shape.has_qkv_conv:
            qc = args[idx]
            idx += 1
        plen, pk, pv, pc, pq, consumed = self._unpack_prefix(list(args[idx:]))
        idx += consumed
        hidden, nk, nv, nc, nq = _layers_v3(self.model, ids, plen + pos, plen, pk, pv, pc, pq, pos, kc, vc, cc, qc)
        logits = self.model.logits_from_head_in(self.model._project_head_in(hidden[:, -1], fast=False))
        state_outs = self._pack_state_outs(nk, nv, nc, nq)
        if self.function == "scored":
            allowed = args[idx].long()
            return (torch.logsumexp(logits, -1), torch.index_select(logits, 1, allowed)) + state_outs
        return (logits,) + state_outs


def graph(model: ZhV3Decoder, function: str) -> nn.Module:
    if function not in FUNCTIONS:
        raise ValueError(function)
    return _V3GraphWrapper(model, function).eval()


# ---- State feeds, runners, and parity checks ------------------------------------------------------

def empty_kv(shape: V3StateShape, batch: int = 1, fill: float = 0.0) -> np.ndarray:
    return np.full((shape.kv_layers, batch, shape.kv_heads, 1, shape.head_dim), fill, np.float32)


def empty_conv(shape: V3StateShape, batch: int = 1, fill: float = 0.0) -> np.ndarray:
    return np.full((shape.conv_layers, batch, shape.conv_window, shape.d_model), fill, np.float32)


def empty_qkv(shape: V3StateShape, batch: int = 1, fill: float = 0.0) -> np.ndarray:
    return np.full((shape.attn_layers, batch, shape.qkv_window, shape.qkv_width), fill, np.float32)


def _pad_tail_left(arr: np.ndarray, length: int, fill: float) -> np.ndarray:
    """Right-aligned conv tail buffer with `fill` written strictly in invalid left frames."""
    out = np.asarray(arr, np.float32).copy()
    w = out.shape[2]
    invalid = max(0, w - int(length))
    if invalid > 0:
        out[:, :, :invalid, :] = fill
    return out


def no_prefix(shape: V3StateShape, fill: float = 0.0) -> dict[str, np.ndarray]:
    d = {
        "prefix_length": np.zeros(1, np.int32),
        "prefix_key": empty_kv(shape, 1, fill),
        "prefix_value": empty_kv(shape, 1, -fill),
    }
    if shape.conv_layers > 0:
        d["prefix_conv"] = empty_conv(shape, 1, fill)
    if shape.has_qkv_conv:
        d["prefix_qkv"] = empty_qkv(shape, 1, fill)
    return d


def as_prefix(
    shape: V3StateShape,
    key: np.ndarray,
    value: np.ndarray,
    conv: np.ndarray | None = None,
    qkv: np.ndarray | None = None,
    length: int | None = None,
    slots: int | None = None,
    fill: float = 0.0,
) -> dict[str, np.ndarray]:
    n = key.shape[3]
    eff_len = n if length is None else int(length)
    width = max(slots or n, n, 1)
    k = np.full((shape.kv_layers, 1, shape.kv_heads, width, shape.head_dim), fill, np.float32)
    v = np.full_like(k, -fill)
    k[:, :, :, :n], v[:, :, :, :n] = key, value
    d = {"prefix_length": np.array([eff_len], np.int32), "prefix_key": k, "prefix_value": v}
    if shape.conv_layers > 0:
        c = empty_conv(shape, 1, fill) if conv is None else _pad_tail_left(conv, eff_len, fill)
        d["prefix_conv"] = c
    if shape.has_qkv_conv:
        q = empty_qkv(shape, 1, fill) if qkv is None else _pad_tail_left(qkv, eff_len, fill)
        d["prefix_qkv"] = q
    return d


def pack_rows(shape: V3StateShape, states: list, width: int | None = None, fill: float = 0.0) -> dict[str, np.ndarray]:
    batch = len(states)
    width = max(width or 0, max((s[0].shape[2] for s in states), default=0), 1)
    k = np.full((shape.kv_layers, batch, shape.kv_heads, width, shape.head_dim), fill, np.float32)
    v = np.full_like(k, -fill)
    pos = np.zeros(batch, np.int32)
    c = empty_conv(shape, batch, fill) if shape.conv_layers > 0 else None
    q = empty_qkv(shape, batch, fill) if shape.has_qkv_conv else None
    for r, st in enumerate(states):
        sk, sv, sc, sq = st
        n = sk.shape[2]
        k[:, r, :, :n], v[:, r, :, :n] = sk, sv
        pos[r] = n
        if c is not None and n > 0:
            c[:, r] = sc
        if q is not None and n > 0:
            q[:, r] = sq
    d = {"position": pos, "key_cache": k, "value_cache": v}
    if c is not None:
        d["conv_cache"] = c
    if q is not None:
        d["qkv_cache"] = q
    return d


def _fp16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def _tuple(x):
    return x if isinstance(x, tuple) else (x,)


class TorchRunnerV3:
    def __init__(self, model: ZhV3Decoder, kv: str = "fp32", graphs=None):
        self.shape = V3StateShape.from_model(model)
        self.graphs = graphs or {f: graph(model, f) for f in FUNCTIONS}
        self.kv = kv

    @torch.inference_mode()
    def __call__(self, function: str, feed: dict):
        state_in = set(self.shape.state_input_names)
        state_out = set(self.shape.state_output_names)
        if self.kv == "fp16":
            feed = {k: (_fp16(v) if k in state_in else v) for k, v in feed.items()}
        names = self.shape.input_names(function)
        args = [torch.as_tensor(np.ascontiguousarray(feed[n])) for n in names]
        outs = _tuple(self.graphs[function](*args))
        if function == "prefix":
            out_names = self.shape.state_output_names
        elif function == "score":
            out_names = ("target_logprobs",)
        elif function == "scored":
            out_names = ("logsumexp", "allowed_logits") + self.shape.state_output_names
        else:
            out_names = ("logits",) + self.shape.state_output_names
        result = {n: t.float().numpy() for n, t in zip(out_names, outs)}
        if self.kv == "fp16":
            result = {k: (_fp16(v) if k in state_out else v) for k, v in result.items()}
        return result


def verify_merged_kv(path) -> dict:
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if (manifest.get("format") != KV_MERGED_FORMAT or manifest.get("status") != "complete"
            or manifest.get("architecture") != ARCHITECTURE):
        raise ValueError(f"Incomplete/unsupported merged ZhV3 KV package: {path}")
    if v2.inventory(path / "model.mlpackage") != manifest["package_files"]:
        raise ValueError(f"Package file inventory changed: {path}")
    return manifest


class CoreMLRunnerV3:
    def __init__(self, path, compute_units: str = "CPU_ONLY", functions=FUNCTIONS):
        ct = coremltools()
        path = Path(path)
        self.manifest = verify_merged_kv(path)
        self.shape = V3StateShape.from_manifest(self.manifest)
        self.kv = np.float16 if self.manifest["variant"]["kv"] == "fp16" else np.float32
        self._state_in = set(self.shape.state_input_names)
        unit = getattr(ct.ComputeUnit, compute_units)
        self.models = {
            f: ct.models.MLModel(str(path / "model.mlpackage"), compute_units=unit, function_name=f)
            for f in functions if f in self.manifest["functions"]
        }

    def __call__(self, function: str, feed: dict):
        wanted = self.shape.input_names(function)
        filtered = {
            k: np.ascontiguousarray(v.astype(self.kv) if k in self._state_in else v)
            for k, v in feed.items() if k in wanted
        }
        out = self.models[function].predict(filtered)
        return {k: np.asarray(v, np.float32) for k, v in out.items()}


def first_scores(function: str, out: dict):
    if function == "scored":
        return out["allowed_logits"] - out["logsumexp"][:, None]
    return out["logits"]


def _empty_row_state(shape: V3StateShape):
    empty_k = np.zeros((shape.kv_layers, shape.kv_heads, 0, shape.head_dim), np.float32)
    empty_v = np.zeros_like(empty_k)
    empty_c = np.zeros((shape.conv_layers, shape.conv_window, shape.d_model), np.float32) if shape.conv_layers > 0 else None
    empty_q = np.zeros((shape.attn_layers, shape.qkv_window, shape.qkv_width), np.float32) if shape.has_qkv_conv else None
    return (empty_k, empty_v, empty_c, empty_q)


def prompt_call(runner, function: str, ids: list[int], allowed=None, fill: float = 0.0):
    shape = runner.shape
    feed = {
        "input_ids": np.array([ids], np.int32),
        **pack_rows(shape, [_empty_row_state(shape)], width=1, fill=fill),
        **no_prefix(shape, fill),
    }
    if function == "scored":
        feed["allowed"] = np.asarray([0] if allowed is None else allowed, np.int32)
    out = runner(function, feed)
    shared = as_prefix(
        shape,
        out["new_key"],
        out["new_value"],
        out.get("new_conv"),
        out.get("new_qkv"),
        length=len(ids),
        fill=fill,
    )
    return out, shared


def prefix_call(runner, ids: list[int], shared=None, fill: float = 0.0):
    shape = runner.shape
    feed = {"input_ids": np.array([ids], np.int32), **(shared or no_prefix(shape, fill))}
    out = runner("prefix", feed)
    n = int(feed["prefix_length"][0])
    key = np.concatenate([feed["prefix_key"][:, :, :, :n], out["new_key"]], 3)
    value = np.concatenate([feed["prefix_value"][:, :, :, :n], out["new_value"]], 3)
    return as_prefix(shape, key, value, out.get("new_conv"), out.get("new_qkv"), length=n + len(ids), fill=fill)


def score_continuations(runner, prefix, continuations, rows: int = SCORE_ROWS, prefill: str = "prefix"):
    shape = runner.shape
    prefix = [int(t) for t in prefix]
    if not prefix or any(not c for c in continuations):
        raise ValueError("Need a non-empty prefix and non-empty continuations.")
    if len(prefix) - 1 + max(len(c) for c in continuations) > shape.context:
        raise ValueError(f"prefix + continuation exceed {shape.context} tokens")
    calls, shared = 0, no_prefix(shape)
    if len(prefix) > 1:
        if prefill == "prefix":
            shared = prefix_call(runner, prefix[:-1])
        else:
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
    def __init__(self, model: ZhV3Decoder):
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


def prepare_reference(bundle, output, text: str = TEXT) -> dict:
    """Build PyTorch FP32 reference fixtures (stateless + 128-step kvbatch-v5 step parity)."""
    bundle, output = Path(bundle), Path(output)
    if output.exists():
        raise ValueError(f"Reference output exists: {output}")
    lm = BundleLMZhV3(bundle)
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
            inp = torch.tensor([ids], dtype=torch.int32)
            arrays[f"{name}_input_ids"] = inp.numpy()
            arrays[f"{name}_logits"] = model(inp.long()).numpy()
    runner = TorchRunnerV3(model, "fp32")
    shape = runner.shape
    shared = no_prefix(shape)
    row_st = _empty_row_state(shape)
    steps = []
    for tok in cases["long"]:
        feed = {
            "input_ids": np.array([[tok]], np.int32),
            **pack_rows(shape, [row_st], width=max(1, row_st[0].shape[2])),
            **shared,
        }
        out = runner("logits", feed)
        steps.append(out["logits"][:, None, :])
        sk, sv, _, _ = row_st
        nk = np.concatenate([sk, out["new_key"][:, 0]], axis=2)
        nv = np.concatenate([sv, out["new_value"][:, 0]], axis=2)
        nc = out["new_conv"][:, 0] if "new_conv" in out else None
        nq = out["new_qkv"][:, 0] if "new_qkv" in out else None
        row_st = (nk, nv, nc, nq)
    arrays["long_kv_step_logits"] = np.concatenate(steps, axis=1).astype(np.float32)
    worst = float(np.abs(arrays["long_kv_step_logits"] - arrays["long_logits"]).max())
    if worst > TOLERANCE:
        raise ValueError(f"kvbatch-v5 step logits differ from stateless by {worst}")

    # Also cross-check ZhV3Decoder.prefill_state/decode_state on short prefix
    st_logits, st_state = model.prefill_state(cases["short"][:4])
    native_steps = [st_logits.numpy()[None, None, :]]
    for tok in cases["short"][4:]:
        lg, st_list = model.decode_state([tok], [st_state])
        st_state = st_list[0]
        native_steps.append(lg.numpy()[0:1, None, :])
    native_arr = np.concatenate(native_steps, axis=1)
    native_worst = float(np.abs(native_arr - arrays["short_logits"][:, 3:len(cases["short"])]).max())
    if native_worst > TOLERANCE:
        raise ValueError(f"native prefill_state/decode_state differs from stateless by {native_worst}")

    output.mkdir(parents=True)
    np.savez_compressed(output / "logits.npz", **arrays)
    info = {
        "format": REFERENCE_FORMAT,
        "release_name": lm.metadata["release_name"],
        "arm": lm.metadata["arm"],
        "checkpoint_step": lm.metadata["checkpoint_step"],
        "checkpoint_sha256": lm.metadata["checkpoint_sha256"],
        "tokenizer_sha256": lm.metadata["tokenizer_sha256"],
        "v3_state_shape": shape.to_dict(),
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
            "native_decode_state_max_abs": native_worst,
            "method": "TorchRunnerV3 kvbatch-v5 logits one token at a time from empty state",
        },
        "policy": "PyTorch preparation fixtures; not Core ML validation, production quality or device timing.",
    }
    write_json(output / "reference.json", info)
    return info


def read_reference(reference, lm: BundleLMZhV3):
    reference = Path(reference)
    info = read_json(reference / "reference.json")
    if (info.get("format") != REFERENCE_FORMAT
            or info["checkpoint_step"] != lm.metadata["checkpoint_step"]
            or info["checkpoint_sha256"] != lm.metadata["checkpoint_sha256"]
            or info["tokenizer_sha256"] != lm.metadata["tokenizer_sha256"]):
        raise ValueError("Reference belongs to another checkpoint/tokenizer.")
    with np.load(reference / "logits.npz", allow_pickle=False) as arrays:
        return info, {name: arrays[name] for name in arrays.files}


@torch.inference_mode()
def trace_stateless(model: ZhV3Decoder):
    g = V3StatelessGraph(model).eval()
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


def example_inputs(shape: V3StateShape, function: str, batch: int = 2, tokens: int = 3, slots: int = 4, prefix: int = 5):
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(8, shape.vocab, (batch, tokens), generator=g, dtype=torch.int32)
    plen = torch.tensor([prefix - 1], dtype=torch.int32)
    prefix_tensors = [
        plen,
        torch.randn(shape.kv_layers, 1, shape.kv_heads, prefix, shape.head_dim, generator=g),
        torch.randn(shape.kv_layers, 1, shape.kv_heads, prefix, shape.head_dim, generator=g),
    ]
    if shape.conv_layers > 0:
        prefix_tensors.append(torch.randn(shape.conv_layers, 1, shape.conv_window, shape.d_model, generator=g))
    if shape.has_qkv_conv:
        prefix_tensors.append(torch.randn(shape.attn_layers, 1, shape.qkv_window, shape.qkv_width, generator=g))
    if function == "prefix":
        return (ids[:1], *prefix_tensors)
    if function == "score":
        tgt = torch.randint(8, shape.vocab, (batch, tokens), generator=g, dtype=torch.int32)
        return (ids, tgt, *prefix_tensors)
    pos = torch.tensor([b % slots for b in range(batch)], dtype=torch.int32)
    priv_tensors = [
        ids,
        pos,
        torch.randn(shape.kv_layers, batch, shape.kv_heads, slots, shape.head_dim, generator=g),
        torch.randn(shape.kv_layers, batch, shape.kv_heads, slots, shape.head_dim, generator=g),
    ]
    if shape.conv_layers > 0:
        priv_tensors.append(torch.randn(shape.conv_layers, batch, shape.conv_window, shape.d_model, generator=g))
    if shape.has_qkv_conv:
        priv_tensors.append(torch.randn(shape.attn_layers, batch, shape.qkv_window, shape.qkv_width, generator=g))
    ex = tuple(priv_tensors + prefix_tensors)
    return ex + (torch.tensor([5, 6, 7], dtype=torch.int32),) if function == "scored" else ex


@torch.inference_mode()
def trace_kv(model: ZhV3Decoder, function: str):
    shape = V3StateShape.from_model(model)
    g = graph(model, function).eval()
    traced = torch.jit.trace(g, example_inputs(shape, function))
    for kw in ({"batch": 3, "tokens": 1, "slots": 7, "prefix": 2}, {"batch": 1, "tokens": 6, "slots": 1, "prefix": 9}):
        ex = example_inputs(shape, function, **kw)
        for a, b in zip(_tuple(traced(*ex)), _tuple(g(*ex))):
            torch.testing.assert_close(a, b, atol=TOLERANCE, rtol=TOLERANCE)
    return traced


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
    shared = as_prefix(
        shape,
        out["new_key"],
        out["new_value"],
        out.get("new_conv"),
        out.get("new_qkv"),
        length=prefix,
        slots=prefix + 2,
        fill=30.0,
    )
    states = []
    for b in range(batch):
        n = own[b]
        if not n:
            states.append(_empty_row_state(shape))
            continue
        o = runner(function, {
            "input_ids": ids[b:b + 1, prefix:prefix + n],
            **pack_rows(shape, [_empty_row_state(shape)], width=1, fill=30.0),
            **shared,
            **extra,
        })
        judge(first_scores(function, o)[0], want(ids[b, :prefix + n]))
        states.append((o["new_key"][:, 0], o["new_value"][:, 0],
                       o["new_conv"][:, 0] if "new_conv" in o else None,
                       o["new_qkv"][:, 0] if "new_qkv" in o else None))
    priv = pack_rows(shape, states, width=max(own) + 2, fill=30.0)
    new = np.stack([ids[b, prefix + own[b]:prefix + own[b] + tokens] for b in range(batch)])
    o = runner(function, {"input_ids": new, **priv, **shared, **extra})
    got = first_scores(function, o)
    for b in range(batch):
        judge(got[b], want(ids[b, :prefix + own[b] + tokens]))
    if batch > 1:
        priv_w = max(own) + 2
        for b in range(batch):
            o1 = runner(function, {
                "input_ids": new[b:b + 1],
                **pack_rows(shape, [states[b]], width=priv_w, fill=30.0),
                **shared,
                **extra,
            })
            for sname in shape.state_output_names:
                judge(o[sname][:, b], o1[sname][:, 0])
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
    worst_state = 0.0
    pairs = ((11, 1), (11, 5), (1, 12), (2, 1), (min(64, shape.context - 8), 1), (3, 0))
    for first, more in pairs:
        if first + more + 4 > shape.context:
            continue
        ids = rng.integers(8, shape.vocab, first + more + 1).astype(np.int32)
        one = prefix_call(runner, ids[:first + more].tolist(), fill=30.0)
        built = prefix_call(runner, ids[:first].tolist(), fill=30.0)
        if more:
            padded = as_prefix(
                shape, built["prefix_key"], built["prefix_value"],
                built.get("prefix_conv"), built.get("prefix_qkv"),
                length=first, slots=first + 2, fill=30.0,
            )
            built = prefix_call(runner, ids[first:first + more].tolist(), padded, fill=30.0)
        for field in ("prefix_key", "prefix_value", "prefix_conv", "prefix_qkv"):
            if field in one:
                if field in ("prefix_conv", "prefix_qkv"):
                    valid = min(first + more, one[field].shape[2])
                    diff = float(np.abs(one[field][:, :, -valid:] - built[field][:, :, -valid:]).max())
                else:
                    diff = float(np.abs(one[field] - built[field]).max())
                worst_state = max(worst_state, diff)
        want = _full(reference, ids)[-1]
        for shared in (one, built):
            padded = as_prefix(
                shape, shared["prefix_key"], shared["prefix_value"],
                shared.get("prefix_conv"), shared.get("prefix_qkv"),
                length=first + more, slots=first + more + 3, fill=30.0,
            )
            out = runner("logits", {
                "input_ids": ids[None, -1:],
                **pack_rows(shape, [_empty_row_state(shape)], width=1, fill=30.0),
                **padded,
            })
            judge(out["logits"][0], want)
    return {"kind": "prefix", "rows": judge.rows, "max_abs": judge.worst,
            "max_abs_state_one_vs_extended": worst_state, "rows_outside_tolerance": judge.outside}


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


class BatchBackendV3:
    """`zh_search.search` and `TrajectoryDecoder` backend wrapping TorchRunnerV3 or CoreMLRunnerV3."""

    def __init__(self, runner, scored: bool = True):
        self.runner = runner
        self.scored = scored
        self.shape = runner.shape
        self.function = "scored" if scored else "logits"
        self.prefix = no_prefix(self.shape)
        self.calls = 0
        self.rows = 0
        self.prefill_calls = 0
        self.model = None
        self.device = "cpu"

    def prefill(self, ids, allowed=None):
        fn = self.function if (self.scored and allowed is not None) else "logits"
        out, self.prefix = prompt_call(self.runner, fn, list(ids), allowed)
        self.prefill_calls += 1
        return torch.from_numpy(np.array(first_scores(fn, out)[0])), _empty_row_state(self.shape)

    def decode(self, tokens, states, allowed=None):
        fn = self.function if (self.scored and allowed is not None) else "logits"
        priv = pack_rows(self.shape, states)
        feed = {"input_ids": np.asarray(tokens, np.int32)[:, None], **priv, **self.prefix}
        if fn == "scored":
            feed["allowed"] = np.asarray(allowed, np.int32)
        out = self.runner(fn, feed)
        self.calls += 1
        self.rows += len(states)
        new_states = []
        for r, (sk, sv, _, _) in enumerate(states):
            nk = np.concatenate([sk, out["new_key"][:, r]], axis=2)
            nv = np.concatenate([sv, out["new_value"][:, r]], axis=2)
            nc = out["new_conv"][:, r] if "new_conv" in out else None
            nq = out["new_qkv"][:, r] if "new_qkv" in out else None
            new_states.append((nk, nv, nc, nq))
        return torch.from_numpy(np.array(first_scores(fn, out))), new_states

    def rescore_candidates(self, sp, context: str, candidates: list[str]) -> tuple[list[float] | None, int]:
        if not candidates:
            return None, 0
        max_c = max(len(sp.encode(c)) for c in candidates)
        resc_toks = len(candidates) * max_c
        ctx_ids = [SPECIAL["bos"], *sp.encode(context)]
        seqs = []
        for cand in candidates:
            piece = sp.encode(context + cand)
            if sp.decode(piece) != context + cand:
                return None, 0
            seq = [SPECIAL["bos"], *piece]
            if not 1 <= len(seq) - 1 <= self.shape.context:
                return None, 0
            seqs.append(seq)
        all_seqs = [ctx_ids, *seqs]
        common = min(len(s) for s in all_seqs)
        for i in range(common):
            if any(s[i] != all_seqs[0][i] for s in all_seqs):
                common = i
                break
        if common < 1 or any(len(s) <= common for s in seqs):
            return None, 0
        head, conts = seqs[0][:common], [s[common:] for s in seqs]
        scores, _ = score_continuations(self.runner, head, conts, prefill="prefix")
        return scores, resc_toks


# ---- Core ML conversion, INT8 block-32 weight quantization & alignment ----------------------------

def v3_parameter_selection(opt, model, block_size: int = 32, weight_threshold: int = WEIGHT_THRESHOLD):
    """Select finite 2D linear / embedding matrices > threshold; keep 3D depthwise convs & norms FP32."""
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
        embedding = (
            normalized.startswith("model_token_embedding_weight")
            or normalized.startswith("model_position_embedding_weight")
        )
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
            record.update(reason="Depthwise conv, norm, mask, or structural constant; left FP32",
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
        "policy": "ZhV3 finite 2D linear + tied embedding (INT8 block32); 3D depthwise convs & norms kept FP32.",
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


def verify_package(path: Path, fmt: str) -> dict:
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    if manifest.get("format") != fmt or manifest.get("status") != "complete" or manifest.get("architecture") != ARCHITECTURE:
        raise ValueError(f"Incomplete/unsupported ZhV3 Core ML package: {path}")
    if v2.inventory(path / "model.mlpackage") != manifest["package_files"]:
        raise ValueError(f"Package file inventory changed: {path}")
    return manifest


def convert_stateless(bundle, output):
    ct = coremltools()
    output = Path(output)
    if output.exists():
        raise ValueError(f"Conversion output exists: {output}")
    lm = BundleLMZhV3(bundle)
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
        "precision_policy": "FP32 parameters and compute; explicit GQA causal attention + unrolled depthwise conv.",
        "conversion_source_sha256": file_sha(Path(__file__)),
    })


class CoreMLStatelessForward:
    def __init__(self, directory, config: ZhV3Config, compute_units: str = "CPU_ONLY"):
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
    lm = BundleLMZhV3(bundle)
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
    optimization, selection = v3_parameter_selection(opt, model)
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
        "precision_policy": "INT8 block32 on 2D linear + embedding; depthwise convs & norms FP32; FP32 compute.",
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
    lm = BundleLMZhV3(bundle)
    shape = V3StateShape.from_model(lm.model)
    b = ct.RangeDim(1, MAX_BATCH, MAX_BATCH)
    t = ct.RangeDim(1, shape.context, {"score": 8, "prefix": 16}.get(function, 1))
    s = ct.RangeDim(1, shape.context, 8)
    p = ct.RangeDim(1, shape.context, 32)
    tensor = lambda name, shp, dtype=np.float32: ct.TensorType(name=name, shape=shp, dtype=dtype)

    prefix_inputs = [
        tensor("prefix_length", (1,), np.int32),
        tensor("prefix_key", (shape.kv_layers, 1, shape.kv_heads, p, shape.head_dim), kv),
        tensor("prefix_value", (shape.kv_layers, 1, shape.kv_heads, p, shape.head_dim), kv),
    ]
    if shape.conv_layers > 0:
        prefix_inputs.append(tensor("prefix_conv", (shape.conv_layers, 1, shape.conv_window, shape.d_model), kv))
    if shape.has_qkv_conv:
        prefix_inputs.append(tensor("prefix_qkv", (shape.attn_layers, 1, shape.qkv_window, shape.qkv_width), kv))

    state_outputs = [("new_key", kv), ("new_value", kv)]
    if shape.conv_layers > 0:
        state_outputs.append(("new_conv", kv))
    if shape.has_qkv_conv:
        state_outputs.append(("new_qkv", kv))

    if function == "prefix":
        inputs = [tensor("input_ids", (1, t), np.int32)] + prefix_inputs
        outputs = state_outputs
    elif function == "score":
        inputs = [tensor("input_ids", (b, t), np.int32), tensor("targets", (b, t), np.int32)] + prefix_inputs
        outputs = [("target_logprobs", np.float32)]
    else:
        priv = [
            tensor("input_ids", (b, t), np.int32),
            tensor("position", (b,), np.int32),
            tensor("key_cache", (shape.kv_layers, b, shape.kv_heads, s, shape.head_dim), kv),
            tensor("value_cache", (shape.kv_layers, b, shape.kv_heads, s, shape.head_dim), kv),
        ]
        if shape.conv_layers > 0:
            priv.append(tensor("conv_cache", (shape.conv_layers, b, shape.conv_window, shape.d_model), kv))
        if shape.has_qkv_conv:
            priv.append(tensor("qkv_cache", (shape.attn_layers, b, shape.qkv_window, shape.qkv_width), kv))
        inputs = priv + prefix_inputs
        if function == "scored":
            inputs.append(ct.TensorType(name="allowed", shape=(ct.RangeDim(1, MAX_ALLOWED, 160),), dtype=np.int32))
            outputs = [("logsumexp", np.float32), ("allowed_logits", np.float32)] + state_outputs
        else:
            outputs = [("logits", np.float32)] + state_outputs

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
    model.short_description = f"{lm.metadata['release_name']} ({lm.metadata.get('arm')}) KV v5 ({function}, {variant})."
    model.user_defined_metadata["bundle_manifest_sha256"] = lm.metadata["bundle_manifest_sha256"]
    _finish_package(output, model, KV_FORMAT, {
        "kind": "source",
        "variant": {"name": variant, **spec},
        "minimum_ios": 18,
        "bundle": lm.metadata,
        "function": function,
        "batch_range": [1, 1 if function == "prefix" else MAX_BATCH],
        "compute_units": "CPU_ONLY",
        "kv_shape": [shape.kv_layers, shape.kv_heads, shape.head_dim],
        "v3_state_shape": shape.to_dict(),
        "input_names": list(shape.input_names(function)),
        "output_names": [n for n, _ in outputs],
        "precision_policy": f"State I/O {spec['kv']}; compute {spec['compute']}",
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
        "v3_state_shape": first["v3_state_shape"],
        "functions": {
            f: {
                "source_manifest_sha256": file_sha(Path(packages[f]) / "manifest.json"),
                "batch_range": m["batch_range"],
                "input_names": m["input_names"],
                "output_names": m["output_names"],
            }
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
    optimization, selection = v3_parameter_selection(opt, model)
    result = opt.linear_quantize_weights(model, config=optimization)
    if not any(name.startswith("constexpr_") for name in inspect_spec(result)["operations"]):
        raise ValueError("No compressed weights found.")
    carried = {k: original[k] for k in ("variant", "minimum_ios", "bundle", "function", "batch_range", "compute_units", "kv_shape", "v3_state_shape", "input_names", "output_names")}
    _finish_package(output, result, KV_FORMAT, {
        **carried,
        "kind": f"int8-b32_{original['variant']['compute']}_compute",
        "recipe": DEPLOYED_RECIPE,
        "source_manifest_sha256": file_sha(source / "manifest.json"),
        "source_alignment_sha256": file_sha(alignment),
        "compression": selection,
        "precision_policy": f"INT8 block32 2D linear + embedding; depthwise convs & norms FP32; state I/O {original['variant']['kv']}.",
        "conversion_source_sha256": file_sha(Path(__file__)),
    })


def align_kv(package: Path, bundle: Path, output: Path, stateless: Path | None = None):
    package, bundle, output = map(Path, (package, bundle, output))
    if output.exists():
        raise ValueError(f"Alignment output exists: {output}")
    manifest = verify_merged_kv(package)
    lm = BundleLMZhV3(bundle)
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
    runner = CoreMLRunnerV3(package)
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
        "v3_state_shape": manifest["v3_state_shape"],
        "source_manifests": {f: e["source_manifest_sha256"] for f, e in manifest["functions"].items()},
        "tolerance": {"atol": manifest["variant"]["tolerance"], "rtol": manifest["variant"]["tolerance"],
                      "per_sum": manifest["variant"]["sum_tolerance"]},
        "checks": checks,
        "conversion_source_sha256": file_sha(Path(__file__)),
    }
    fresh_directory(output)
    write_json(output / "alignment.json", report)
    return report
