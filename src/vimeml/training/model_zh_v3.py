"""Modular 20M zh-v3 decoder family for orthogonal mobile-architecture screening.

Supports independent-layer Arch2 blocks with:
- Decoupled tied embedding/head bottleneck (`d_emb != d_model`)
- Non-uniform per-layer SwiGLU width (`layer_d_ffs`, OpenELM style)
- Loop-free cross-layer KV cache sharing (`kv_sources`)
- Hybrid causal gated depthwise short-convolution layers (`layer_kinds = ("conv", ...)`)
- Attention-internal causal depthwise Q/K/V short convolutions (`qkv_conv_kernel`)
- Dual-exit shared-head training/search (`fast_exit_layer`, LayerSkip style)
- Optional logit softcapping (`logit_softcap`)

All inference helpers (`prefill_state`, `decode_state`, `predict_prefill`, `predict_extend`)
preserve exact numerical parity with the stateless causal `forward` pass.
"""
import copy
from dataclasses import asdict, dataclass
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from vimeml.training.model_v2 import RMSNorm, token_loss
from vimeml.training.model_zh800m_arch2 import sdpa_gqa

FORMAT = "vimeml_tiny_gpt_zh_v3"
ARCHITECTURE = "tiny_gpt_zh_v3"
QUERY_TOKENS = 1 << 15


def _as_tuple(value):
    if value is None:
        return ()
    return tuple(value)


@dataclass(frozen=True)
class ZhV3Config:
    vocab_size: int = 12288
    context_length: int = 128
    d_model: int = 320
    d_emb: int = 320
    n_layers: int = 16
    n_heads: int = 5
    n_kv_heads: int = 1
    d_ff: int = 768
    layer_d_ffs: tuple[int, ...] = ()
    layer_kinds: tuple[str, ...] = ()
    kv_sources: tuple[int, ...] = ()
    conv_kernel: int = 5
    qkv_conv_kernel: int = 0
    fast_exit_layer: int = 0
    fast_exit_weight: float = 0.30
    fast_self_kl_weight: float = 0.10
    logit_softcap: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    mtp_weight: float = 0.0
    mtp_d_ff: int = 512
    fused_qkv: bool = False
    fused_ffn: bool = False
    pos_encoding: str = "rope"
    qk_norm: bool = True

    def __post_init__(self):
        object.__setattr__(self, "layer_d_ffs", tuple(int(x) for x in _as_tuple(self.layer_d_ffs)))
        object.__setattr__(self, "layer_kinds", tuple(str(x) for x in _as_tuple(self.layer_kinds)))
        object.__setattr__(self, "kv_sources", tuple(int(x) for x in _as_tuple(self.kv_sources)))

        if min(self.vocab_size, self.context_length, self.d_model, self.d_emb, self.n_layers,
               self.n_heads, self.n_kv_heads, self.d_ff) < 1:
            raise ValueError("zh-v3 requires positive dimensions and layer/head counts")
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")
        if (self.d_model // self.n_heads) % 2 or self.dropout != 0.0:
            raise ValueError("zh-v3 requires an even head_dim and dropout=0.0")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("norm_eps must be finite and positive")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if not math.isfinite(self.logit_softcap) or self.logit_softcap < 0:
            raise ValueError("logit_softcap must be finite and non-negative")

        if self.layer_d_ffs:
            if len(self.layer_d_ffs) != self.n_layers or min(self.layer_d_ffs) < 1:
                raise ValueError("layer_d_ffs must be empty or length n_layers with positive ints")
        if self.layer_kinds:
            if len(self.layer_kinds) != self.n_layers or any(k not in ("attn", "conv") for k in self.layer_kinds):
                raise ValueError("layer_kinds must be empty or length n_layers of 'attn'/'conv'")
        if self.kv_sources:
            if len(self.kv_sources) != self.n_layers:
                raise ValueError("kv_sources must be empty or length n_layers")

        kinds = self.resolved_kinds
        sources = self.resolved_kv_sources
        for i, (kind, src) in enumerate(zip(kinds, sources)):
            if kind == "conv":
                if src != -1:
                    raise ValueError(f"conv layer {i} cannot specify kv_source={src}")
            elif src != -1:
                if not 0 <= src < i:
                    raise ValueError(f"layer {i} kv_source={src} must satisfy 0 <= src < {i}")
                if kinds[src] != "attn" or sources[src] != -1:
                    raise ValueError(f"layer {i} kv_source={src} must point to a KV-owning 'attn' layer")

        if any(k == "conv" for k in kinds) and self.conv_kernel < 2:
            raise ValueError("conv_kernel must be >= 2 when any layer uses kind='conv'")
        if self.qkv_conv_kernel != 0 and self.qkv_conv_kernel < 2:
            raise ValueError("qkv_conv_kernel must be 0 or >= 2")

        if self.fast_exit_layer != 0:
            if not 1 <= self.fast_exit_layer < self.n_layers:
                raise ValueError("fast_exit_layer must be 0 or in [1, n_layers - 1]")
            if not 0.0 < self.fast_exit_weight < 1.0:
                raise ValueError("fast_exit_weight must be in (0, 1)")
            if self.fast_self_kl_weight < 0.0 or not math.isfinite(self.fast_self_kl_weight):
                raise ValueError("fast_self_kl_weight must be finite and >= 0")

        if not math.isfinite(self.mtp_weight) or self.mtp_weight < 0.0:
            raise ValueError("mtp_weight must be finite and non-negative")
        if self.mtp_weight > 0.0 and self.mtp_d_ff < 1:
            raise ValueError("mtp_d_ff must be positive when mtp_weight > 0")
        if self.mtp_weight > 0.0 and self.fast_exit_layer > 0:
            raise ValueError("mtp_weight > 0 and fast_exit_layer > 0 are mutually exclusive")
        if not isinstance(self.fused_qkv, bool) or not isinstance(self.fused_ffn, bool) or not isinstance(self.qk_norm, bool):
            raise ValueError("fused_qkv, fused_ffn, and qk_norm must be booleans")
        if self.pos_encoding not in ("rope", "learned"):
            raise ValueError("pos_encoding must be 'rope' or 'learned'")
        if self.fused_qkv and self.qkv_conv_kernel > 1:
            raise ValueError("fused_qkv requires qkv_conv_kernel == 0")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def resolved_d_ffs(self) -> tuple[int, ...]:
        return self.layer_d_ffs if self.layer_d_ffs else (self.d_ff,) * self.n_layers

    @property
    def resolved_kinds(self) -> tuple[str, ...]:
        return self.layer_kinds if self.layer_kinds else ("attn",) * self.n_layers

    @property
    def resolved_kv_sources(self) -> tuple[int, ...]:
        return self.kv_sources if self.kv_sources else (-1,) * self.n_layers

    @property
    def kv_cache_layers(self) -> int:
        return sum(1 for k, s in zip(self.resolved_kinds, self.resolved_kv_sources) if k == "attn" and s == -1)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE in FP32 preserving `x.dtype` (`x` [B, H, T, D], `positions` [T] or [B, T])."""
    angles = positions.to(torch.float32)[..., None] * inv_freq
    angles = torch.cat([angles, angles], dim=-1)
    if angles.ndim == 2:
        angles = angles[None]
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]
    xf = x.float()
    half = x.shape[-1] // 2
    rotated = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
    return (xf * cos + rotated * sin).to(x.dtype)


def _causal_dw_conv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Causal depthwise 1D conv on [B, T, C] with weight [C, 1, K]."""
    k = weight.shape[-1]
    padded = F.pad(x.transpose(1, 2), (k - 1, 0))
    return F.conv1d(padded, weight, groups=weight.shape[0]).transpose(1, 2)


def _causal_dw_conv_with_tail(
    x: torch.Tensor, prev: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Incremental causal depthwise 1D conv using rolling tail `prev` [B, K-1, C]."""
    w = weight.shape[-1] - 1
    cat = torch.cat([prev, x], dim=1)
    out = F.conv1d(cat.transpose(1, 2).contiguous(), weight, groups=weight.shape[0]).transpose(1, 2)
    return out, cat[:, -w:, :]


def _extract_tail(pre: torch.Tensor, lengths: torch.Tensor, w: int) -> torch.Tensor:
    """Extract per-row left-zero-padded last `w` frames before `lengths[r]` from [P, T, C]."""
    batch, _, channels = pre.shape
    offs = torch.arange(w, device=pre.device) - w
    idx = lengths[:, None] + offs[None, :]
    valid = idx >= 0
    gathered = pre.gather(1, idx.clamp(min=0)[:, :, None].expand(batch, w, channels))
    return torch.where(valid[:, :, None], gathered, torch.zeros_like(gathered))


def _apply_softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    if cap > 0.0:
        return torch.tanh(logits.float() / cap).to(logits.dtype) * cap
    return logits


class SwiGLUWidth(nn.Module):
    def __init__(self, d_model: int, d_ff: int, fused: bool = False):
        super().__init__()
        self.fused = fused
        if fused:
            self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
            self.gate = None
            self.up = None
        else:
            self.gate_up = None
            self.gate = nn.Linear(d_model, d_ff, bias=False)
            self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.gate_up is not None:
            gate, up = self.gate_up(hidden).chunk(2, dim=-1)
            return self.down(F.silu(gate) * up)
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class ZhV3AttentionBlock(nn.Module):
    kind = "attn"

    def __init__(self, config: ZhV3Config, d_ff: int, kv_source: int):
        super().__init__()
        self.heads = config.n_heads
        self.kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.q_width = self.heads * self.head_dim
        self.kv_width = self.kv_heads * self.head_dim
        self.kv_source = kv_source
        self.owns_kv = kv_source == -1
        self.qkv_conv_kernel = config.qkv_conv_kernel
        self.use_rope = config.pos_encoding == "rope"
        self.use_qk_norm = config.qk_norm
        self.fused_qkv = config.fused_qkv and self.owns_kv

        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        if self.fused_qkv:
            self.qkv = nn.Linear(config.d_model, self.q_width + 2 * self.kv_width, bias=False)
            self.query = None
            self.key = None
            self.value = None
        else:
            self.qkv = None
            self.query = nn.Linear(config.d_model, self.q_width, bias=False)
            if self.owns_kv:
                self.key = nn.Linear(config.d_model, self.kv_width, bias=False)
                self.value = nn.Linear(config.d_model, self.kv_width, bias=False)
            else:
                self.key = None
                self.value = None
        self.query_norm = RMSNorm(self.head_dim, config.norm_eps) if self.use_qk_norm else None
        self.key_norm = RMSNorm(self.head_dim, config.norm_eps) if (self.owns_kv and self.use_qk_norm) else None

        if self.qkv_conv_kernel > 1:
            self.q_conv = nn.Conv1d(self.q_width, self.q_width, self.qkv_conv_kernel,
                                    groups=self.q_width, bias=False)
            if self.owns_kv:
                self.k_conv = nn.Conv1d(self.kv_width, self.kv_width, self.qkv_conv_kernel,
                                        groups=self.kv_width, bias=False)
                self.v_conv = nn.Conv1d(self.kv_width, self.kv_width, self.qkv_conv_kernel,
                                        groups=self.kv_width, bias=False)
            else:
                self.k_conv = None
                self.v_conv = None
        else:
            self.q_conv = None
            self.k_conv = None
            self.v_conv = None

        self.projection = nn.Linear(self.q_width, config.d_model, bias=False)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLUWidth(config.d_model, d_ff, fused=config.fused_ffn)

    def _project_raw_qkv(self, normed: torch.Tensor):
        if self.qkv is not None:
            return self.qkv(normed).split((self.q_width, self.kv_width, self.kv_width), dim=-1)
        q_raw = self.query(normed)
        if self.owns_kv:
            return q_raw, self.key(normed), self.value(normed)
        return q_raw, None, None

    def forward_full(self, hidden, positions, inv_freq, kv_slots):
        batch, time = hidden.shape[:2]
        normed = self.attn_norm(hidden)
        q_raw, k_raw, v_raw = self._project_raw_qkv(normed)
        if self.q_conv is not None:
            q_raw = _causal_dw_conv(q_raw, self.q_conv.weight)
        q = q_raw.view(batch, time, self.heads, self.head_dim)
        if self.query_norm is not None:
            q = self.query_norm(q)
        q = q.transpose(1, 2)
        if self.owns_kv:
            if self.k_conv is not None:
                k_raw = _causal_dw_conv(k_raw, self.k_conv.weight)
                v_raw = _causal_dw_conv(v_raw, self.v_conv.weight)
            k = k_raw.view(batch, time, self.kv_heads, self.head_dim)
            if self.key_norm is not None:
                k = self.key_norm(k)
            k = k.transpose(1, 2)
            v = v_raw.view(batch, time, self.kv_heads, self.head_dim).transpose(1, 2)
            if self.use_rope:
                q = apply_rope(q, positions, inv_freq).to(v.dtype)
                k = apply_rope(k, positions, inv_freq).to(v.dtype)
            else:
                q = q.to(v.dtype)
                k = k.to(v.dtype)
        else:
            k, v = kv_slots[self.kv_source]
            q = apply_rope(q, positions, inv_freq).to(v.dtype) if self.use_rope else q.to(v.dtype)
        attended = sdpa_gqa(q, k, v, is_causal=True)
        out = attended.transpose(1, 2).reshape(batch, time, self.q_width)
        hidden = hidden + self.projection(out)
        hidden = hidden + self.ffn(self.ffn_norm(hidden))
        return hidden, (k, v) if self.owns_kv else None


class ZhV3MTPHead(nn.Module):
    """Training-only 2-step auxiliary predictor discarded at deployment export (0 inference cost)."""

    def __init__(self, config: ZhV3Config):
        super().__init__()
        self.emb_norm = RMSNorm(config.d_model, config.norm_eps)
        self.fuse = nn.Linear(config.d_emb + config.d_model, config.d_model, bias=False)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLUWidth(config.d_model, config.mtp_d_ff)
        self.out_norm = RMSNorm(config.d_model, config.norm_eps)
        if config.d_emb != config.d_model:
            self.head_down = nn.Linear(config.d_model, config.d_emb, bias=False)
            self.head_norm = RMSNorm(config.d_emb, config.norm_eps)
        else:
            self.head_down = None
            self.head_norm = None

    def forward(self, prev_head_in: torch.Tensor, next_embed: torch.Tensor) -> torch.Tensor:
        h = self.fuse(torch.cat([prev_head_in, self.emb_norm(next_embed)], dim=-1))
        h = h + self.ffn(self.ffn_norm(h))
        h = self.out_norm(h)
        if self.head_down is not None:
            h = self.head_norm(self.head_down(h))
        return h


class ZhV3ShortConvBlock(nn.Module):
    kind = "conv"

    def __init__(self, config: ZhV3Config, d_ff: int):
        super().__init__()
        self.conv_kernel = config.conv_kernel
        self.mixer_norm = RMSNorm(config.d_model, config.norm_eps)
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_model, bias=False)
        self.dw_conv = nn.Conv1d(config.d_model, config.d_model, config.conv_kernel,
                                 groups=config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLUWidth(config.d_model, d_ff, fused=config.fused_ffn)

    def forward_full(self, hidden):
        normed = self.mixer_norm(hidden)
        u, v = self.in_proj(normed).chunk(2, dim=-1)
        v_conv = _causal_dw_conv(v, self.dw_conv.weight)
        hidden = hidden + self.out_proj(F.silu(u) * v_conv)
        return hidden + self.ffn(self.ffn_norm(hidden))


class ZhV3Decoder(nn.Module):
    # Own eager forward (RoPE, no dropout/position embedding); not a TinyGPTV4 descendant.
    # fp32_evaluation swaps in type(model).forward instead of TinyGPTV4.forward.
    packed_training = True

    def __init__(self, config: ZhV3Config = ZhV3Config()):
        super().__init__()
        self.config = config
        self.d_ffs = config.resolved_d_ffs
        self.kinds = config.resolved_kinds
        self.kv_sources = config.resolved_kv_sources
        self.kv_cache_layers = config.kv_cache_layers
        self.has_fast_exit = config.fast_exit_layer > 0
        self.has_mtp = config.mtp_weight > 0.0
        self.search_use_fast_exit = False
        self._compiled_hidden = None

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_emb)
        self.position_embedding = (
            nn.Embedding(config.context_length, config.d_model)
            if config.pos_encoding == "learned"
            else None
        )
        if config.d_emb != config.d_model:
            self.embed_up = nn.Linear(config.d_emb, config.d_model, bias=False)
            self.head_down = nn.Linear(config.d_model, config.d_emb, bias=False)
            self.head_norm = RMSNorm(config.d_emb, config.norm_eps)
        else:
            self.embed_up = None
            self.head_down = None
            self.head_norm = None

        blocks = []
        for kind, d_ff, src in zip(self.kinds, self.d_ffs, self.kv_sources):
            if kind == "attn":
                blocks.append(ZhV3AttentionBlock(config, d_ff, src))
            else:
                blocks.append(ZhV3ShortConvBlock(config, d_ff))
        self.blocks = nn.ModuleList(blocks)

        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        if self.has_fast_exit:
            self.fast_norm = RMSNorm(config.d_model, config.norm_eps)
            if config.d_emb != config.d_model:
                self.fast_head_down = nn.Linear(config.d_model, config.d_emb, bias=False)
                self.fast_head_norm = RMSNorm(config.d_emb, config.norm_eps)
            else:
                self.fast_head_down = None
                self.fast_head_norm = None
        else:
            self.fast_norm = None
            self.fast_head_down = None
            self.fast_head_norm = None

        self.mtp = ZhV3MTPHead(config) if self.has_mtp else None
        self.lm_head = nn.Linear(config.d_emb, config.vocab_size, bias=False)

        inverse = config.rope_theta ** (-torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        self.register_buffer("inv_freq", inverse, persistent=False)

        self.apply(self._initialize)
        self.lm_head.weight = self.token_embedding.weight
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for block in self.blocks:
            if isinstance(block, ZhV3AttentionBlock):
                nn.init.normal_(block.projection.weight, std=residual_std)
                nn.init.normal_(block.ffn.down.weight, std=residual_std)
                if block.q_conv is not None:
                    cstd = 0.02 / math.sqrt(block.qkv_conv_kernel)
                    nn.init.normal_(block.q_conv.weight, std=cstd)
                    if block.k_conv is not None:
                        nn.init.normal_(block.k_conv.weight, std=cstd)
                        nn.init.normal_(block.v_conv.weight, std=cstd)
            else:
                nn.init.normal_(block.out_proj.weight, std=residual_std)
                nn.init.normal_(block.ffn.down.weight, std=residual_std)
                nn.init.normal_(block.dw_conv.weight, std=0.02 / math.sqrt(block.conv_kernel))
        if self.mtp is not None:
            nn.init.normal_(self.mtp.ffn.down.weight, std=residual_std)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(input_ids)
        return self.embed_up(x) if self.embed_up is not None else x

    def _embed_at(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        x = self._embed(input_ids)
        if self.position_embedding is not None:
            x = x + self.position_embedding(positions)
        return x

    def _project_head_in(self, hidden: torch.Tensor, *, fast: bool = False) -> torch.Tensor:
        if fast:
            x = self.fast_norm(hidden)
            if self.fast_head_down is not None:
                x = self.fast_head_norm(self.fast_head_down(x))
            return x
        x = self.final_norm(hidden)
        if self.head_down is not None:
            x = self.head_norm(self.head_down(x))
        return x

    def project_logits(self, hidden: torch.Tensor, *, fast: bool = False) -> torch.Tensor:
        return _apply_softcap(self.lm_head(self._project_head_in(hidden, fast=fast)), self.config.logit_softcap)

    def logits_from_head_in(self, head_in: torch.Tensor) -> torch.Tensor:
        return _apply_softcap(self.lm_head(head_in), self.config.logit_softcap)

    def positions_for(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.context_length:
            raise ValueError("Expected [batch, time] input within model context")
        return torch.arange(input_ids.shape[1], device=input_ids.device)

    def _hidden_full(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self._embed_at(input_ids, positions)
        kv_slots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for i, block in enumerate(self.blocks):
            if isinstance(block, ZhV3AttentionBlock):
                hidden, kv = block.forward_full(hidden, positions, self.inv_freq, kv_slots)
                if kv is not None:
                    kv_slots[i] = kv
            else:
                hidden = block.forward_full(hidden)
        return self._project_head_in(hidden, fast=False)

    def _hidden_dual(self, input_ids: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._embed_at(input_ids, positions)
        kv_slots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        fast_h = None
        exit_idx = self.config.fast_exit_layer - 1
        for i, block in enumerate(self.blocks):
            if isinstance(block, ZhV3AttentionBlock):
                hidden, kv = block.forward_full(hidden, positions, self.inv_freq, kv_slots)
                if kv is not None:
                    kv_slots[i] = kv
            else:
                hidden = block.forward_full(hidden)
            if i == exit_idx:
                fast_h = self._project_head_in(hidden, fast=True)
        return self._project_head_in(hidden, fast=False), fast_h

    def forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        fn = self._compiled_hidden if self.training else None
        if self.has_fast_exit:
            return (fn or self._hidden_dual)(input_ids, positions)
        return (fn or self._hidden_full)(input_ids, positions), None

    def forward_dual(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.has_fast_exit:
            raise ValueError("forward_dual requires fast_exit_layer > 0")
        positions = self.positions_for(input_ids)
        full_h, fast_h = self.forward_hidden(input_ids, positions)
        return self.logits_from_head_in(full_h), self.logits_from_head_in(fast_h)

    def _ce_loss_sum(self, head_in: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        valid = labels != -100
        logits = self.logits_from_head_in(head_in[valid])
        return F.cross_entropy(logits, labels[valid], reduction="sum")

    def mtp_valid_mask(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if input_ids.shape[1] < 2:
            return torch.zeros((input_ids.shape[0], 0), dtype=torch.bool, device=input_ids.device)
        return (labels[:, 1:] != -100) & (input_ids[:, 1:] != 0) & (input_ids[:, 1:] != 2)

    def mtp_head_in(self, full_h: torch.Tensor, input_ids: torch.Tensor, valid_mtp: torch.Tensor) -> torch.Tensor:
        next_emb = self._embed(input_ids[:, 1:])
        return self.mtp(full_h[:, :-1][valid_mtp], next_emb[valid_mtp])

    def forward_kd_with_mtp(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: torch.Tensor,
        alpha: float,
        temperature: float,
        hard: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = self.positions_for(input_ids)
        full_h, _ = self.forward_hidden(input_ids, positions)
        logits = self.logits_from_head_in(full_h)
        if not (self.has_mtp and self.training and input_ids.shape[1] >= 2):
            return logits, logits.new_zeros(())
        valid_mtp = self.mtp_valid_mask(input_ids, labels)
        total_mtp_count = valid_mtp.sum()
        main_count = (labels != -100).sum()
        mtp_h = self.mtp_head_in(full_h, input_ids, valid_mtp)
        mtp_logits = self.logits_from_head_in(mtp_h).float()
        mtp_targets = labels[:, 1:][valid_mtp]
        if hard is None or not bool(hard.any()):
            ce = F.cross_entropy(mtp_logits, mtp_targets, reduction="sum")
            t_log = F.log_softmax(teacher_logits[:, 1:][valid_mtp].float() / temperature, dim=-1)
            kl = (t_log.exp() * (t_log - F.log_softmax(mtp_logits / temperature, dim=-1))).sum() * (temperature ** 2)
            mtp_loss_sum = (1.0 - alpha) * ce + alpha * kl
        else:
            ce_each = F.cross_entropy(mtp_logits, mtp_targets, reduction="none")
            soft_sel = (~hard)[:, None].expand_as(valid_mtp)[valid_mtp]
            hard_sel = ~soft_sel
            mtp_loss_sum = ce_each[hard_sel].sum()
            if bool(soft_sel.any()):
                s_logits = mtp_logits[soft_sel]
                t_log = F.log_softmax(teacher_logits[:, 1:][valid_mtp][soft_sel].float() / temperature, dim=-1)
                kl = (t_log.exp() * (t_log - F.log_softmax(s_logits / temperature, dim=-1))).sum() * (temperature ** 2)
                mtp_loss_sum = mtp_loss_sum + (1.0 - alpha) * ce_each[soft_sel].sum() + alpha * kl
        scale = self.config.mtp_weight * (main_count.float() / total_mtp_count.clamp(min=1).float())
        scale = torch.where(total_mtp_count > 0, scale, scale.new_zeros(()))
        return logits, mtp_loss_sum * scale

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, token_weights=None):
        positions = self.positions_for(input_ids)
        full_h, fast_h = self.forward_hidden(input_ids, positions)
        if labels is None:
            if self.search_use_fast_exit and fast_h is not None:
                return self.logits_from_head_in(fast_h)
            return self.logits_from_head_in(full_h)
        if labels.shape != input_ids.shape:
            raise ValueError("Labels must match inputs; labels are already shifted by DataLoader.")
        if not self.has_fast_exit or not self.training:
            if self.config.logit_softcap == 0.0:
                out = token_loss(self.lm_head, full_h, input_ids, labels, token_weights)
            else:
                valid = labels != -100
                logits = self.logits_from_head_in(full_h[valid])
                if token_weights is None:
                    out = {"loss_sum": F.cross_entropy(logits, labels[valid], reduction="sum"),
                           "token_count": valid.sum()}
                else:
                    losses = F.cross_entropy(logits, labels[valid], reduction="none")
                    out = {"loss_sum": (losses * token_weights[valid].to(losses.dtype)).sum(),
                           "token_count": valid.sum(), "token_losses": losses.detach()}
            if self.has_mtp and self.training and input_ids.shape[1] >= 2:
                valid_mtp = self.mtp_valid_mask(input_ids, labels)
                mtp_count = valid_mtp.sum()
                mtp_h = self.mtp_head_in(full_h, input_ids, valid_mtp)
                mtp_logits = self.logits_from_head_in(mtp_h).float()
                mtp_targets = labels[:, 1:][valid_mtp]
                if token_weights is None:
                    mtp_ce = F.cross_entropy(mtp_logits, mtp_targets, reduction="sum")
                else:
                    mtp_ce = (F.cross_entropy(mtp_logits, mtp_targets, reduction="none")
                              * token_weights[:, 1:][valid_mtp].float()).sum()
                scale = (out["token_count"].to(mtp_ce.dtype) / mtp_count.clamp(min=1).to(mtp_ce.dtype))
                scale = torch.where(
                    mtp_count > 0,
                    scale,
                    torch.zeros((), device=mtp_ce.device, dtype=mtp_ce.dtype),
                )
                out = {**out, "loss_sum": out["loss_sum"] + self.config.mtp_weight * mtp_ce * scale}
            return out

        valid = labels != -100
        full_logits = self.logits_from_head_in(full_h[valid]).float()
        fast_logits = self.logits_from_head_in(fast_h[valid]).float()
        targets = labels[valid]
        full_ce = F.cross_entropy(full_logits, targets, reduction="sum")
        fast_ce = F.cross_entropy(fast_logits, targets, reduction="sum")
        w = self.config.fast_exit_weight
        loss_sum = (1.0 - w) * full_ce + w * fast_ce
        kl_w = self.config.fast_self_kl_weight
        if kl_w > 0.0:
            p_full_log = F.log_softmax(full_logits.detach(), dim=-1)
            p_fast_log = F.log_softmax(fast_logits, dim=-1)
            self_kl = (p_full_log.exp() * (p_full_log - p_fast_log)).sum()
            loss_sum = loss_sum + kl_w * self_kl
        return {"loss_sum": loss_sum, "token_count": valid.sum()}

    def compile_backbone(self):
        target = self._hidden_dual if self.has_fast_exit else self._hidden_full
        compiled = torch.compile(target, fullgraph=True, dynamic=True)
        self._compiled_hidden = compiled

        def forward(module, input_ids, labels=None, token_weights=None):
            return ZhV3Decoder.forward(module, input_ids, labels, token_weights)

        self.forward = MethodType(forward, self)
        return {
            "implementation": "torch.compile zh-v3 hidden stack; eager valid-token head and CE",
            "dynamic_shapes": True,
            "state_dict_unchanged": True,
            "checkpoint_inference": "Plain ZhV3Decoder",
        }

    # --- Incremental search backend (`ModelBatchBackend`) ---

    def _active_limit(self, use_fast_exit: bool | None) -> tuple[int, bool]:
        use_fast = (self.search_use_fast_exit if use_fast_exit is None else use_fast_exit) and self.has_fast_exit
        return (self.config.fast_exit_layer if use_fast else self.config.n_layers), use_fast

    @torch.inference_mode()
    def prefill_state(self, ids: list[int], use_fast_exit: bool | None = None):
        if not 1 <= len(ids) <= self.config.context_length:
            raise ValueError("Prompt outside the model context")
        device = self.token_embedding.weight.device
        limit, use_fast = self._active_limit(use_fast_exit)
        size = len(ids)
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        positions = torch.arange(size, device=device)
        causal = positions[:, None] >= positions[None, :]
        hidden = self._embed_at(tokens, positions)
        kv_state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        conv_state: dict[int, dict[str, torch.Tensor]] = {}
        for i in range(limit):
            block = self.blocks[i]
            if isinstance(block, ZhV3AttentionBlock):
                normed = block.attn_norm(hidden)
                q_raw, k_raw, v_raw = block._project_raw_qkv(normed)
                cs: dict[str, torch.Tensor] = {}
                if block.q_conv is not None:
                    w = block.qkv_conv_kernel - 1
                    cs["q"] = _extract_tail(q_raw, torch.tensor([size], device=device), w)[0]
                    q_raw = _causal_dw_conv(q_raw, block.q_conv.weight)
                q = q_raw.view(1, size, block.heads, block.head_dim)
                if block.query_norm is not None:
                    q = block.query_norm(q)
                q = q.transpose(1, 2)
                if block.owns_kv:
                    if block.k_conv is not None:
                        w = block.qkv_conv_kernel - 1
                        cs["k"] = _extract_tail(k_raw, torch.tensor([size], device=device), w)[0]
                        cs["v"] = _extract_tail(v_raw, torch.tensor([size], device=device), w)[0]
                        k_raw = _causal_dw_conv(k_raw, block.k_conv.weight)
                        v_raw = _causal_dw_conv(v_raw, block.v_conv.weight)
                    k = k_raw.view(1, size, block.kv_heads, block.head_dim)
                    if block.key_norm is not None:
                        k = block.key_norm(k)
                    k = k.transpose(1, 2)
                    v = v_raw.view(1, size, block.kv_heads, block.head_dim).transpose(1, 2)
                    if block.use_rope:
                        q = apply_rope(q, positions, self.inv_freq).to(v.dtype)
                        k = apply_rope(k, positions, self.inv_freq).to(v.dtype)
                    else:
                        q = q.to(v.dtype)
                        k = k.to(v.dtype)
                    kv_state[i] = (k[0], v[0])
                else:
                    k0, v0 = kv_state[block.kv_source]
                    k, v = k0[None], v0[None]
                    q = apply_rope(q, positions, self.inv_freq).to(v.dtype) if block.use_rope else q.to(v.dtype)
                if cs:
                    conv_state[i] = cs
                attended = sdpa_gqa(q, k, v, attn_mask=causal)
                hidden = hidden + block.projection(attended.transpose(1, 2).reshape(1, size, block.q_width))
                hidden = hidden + block.ffn(block.ffn_norm(hidden))
            else:
                normed = block.mixer_norm(hidden)
                u, v = block.in_proj(normed).chunk(2, dim=-1)
                w = block.conv_kernel - 1
                conv_state[i] = {"v": _extract_tail(v, torch.tensor([size], device=device), w)[0]}
                v_conv = _causal_dw_conv(v, block.dw_conv.weight)
                hidden = hidden + block.out_proj(F.silu(u) * v_conv)
                hidden = hidden + block.ffn(block.ffn_norm(hidden))
        logits = self.project_logits(hidden[0, -1], fast=use_fast).float()
        return logits, (size, kv_state, conv_state)

    @torch.inference_mode()
    def decode_state(self, tokens: list[int], states: list, use_fast_exit: bool | None = None):
        device = self.token_embedding.weight.device
        limit, use_fast = self._active_limit(use_fast_exit)
        batch = len(states)
        lengths = [s[0] for s in states]
        if max(lengths) + 1 > self.config.context_length:
            raise ValueError("Context overflow")
        slots = max(lengths) + 1
        position = torch.tensor(lengths, device=device)
        index = torch.arange(slots, device=device)
        write = (index[None, :] == position[:, None])[:, None, :, None]
        mask = (index[None, :] > position[:, None]).float()[:, None, None, :] * (-1e9)
        hidden = self._embed_at(torch.tensor(tokens, dtype=torch.long, device=device)[:, None], position[:, None])

        new_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        full_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        new_conv: dict[int, dict[str, torch.Tensor]] = {}
        for i in range(limit):
            block = self.blocks[i]
            if isinstance(block, ZhV3AttentionBlock):
                normed = block.attn_norm(hidden)
                q_raw, k_raw, v_raw = block._project_raw_qkv(normed)
                cs_new: dict[str, torch.Tensor] = {}
                if block.q_conv is not None:
                    prev_q = torch.stack([s[2][i]["q"] for s in states], dim=0)
                    q_raw, next_q = _causal_dw_conv_with_tail(q_raw, prev_q, block.q_conv.weight)
                    cs_new["q"] = next_q
                q = q_raw.view(batch, 1, block.heads, block.head_dim)
                if block.query_norm is not None:
                    q = block.query_norm(q)
                q = q.transpose(1, 2)
                if block.owns_kv:
                    if block.k_conv is not None:
                        prev_k = torch.stack([s[2][i]["k"] for s in states], dim=0)
                        prev_v = torch.stack([s[2][i]["v"] for s in states], dim=0)
                        k_raw, next_k = _causal_dw_conv_with_tail(k_raw, prev_k, block.k_conv.weight)
                        v_raw, next_v = _causal_dw_conv_with_tail(v_raw, prev_v, block.v_conv.weight)
                        cs_new["k"] = next_k
                        cs_new["v"] = next_v
                    k = k_raw.view(batch, 1, block.kv_heads, block.head_dim)
                    if block.key_norm is not None:
                        k = block.key_norm(k)
                    k = k.transpose(1, 2)
                    v = v_raw.view(batch, 1, block.kv_heads, block.head_dim).transpose(1, 2)
                    if block.use_rope:
                        q = apply_rope(q, position[:, None], self.inv_freq).to(v.dtype)
                        k = apply_rope(k, position[:, None], self.inv_freq).to(v.dtype)
                    else:
                        q = q.to(v.dtype)
                        k = k.to(v.dtype)
                    k_cache = torch.zeros(batch, block.kv_heads, slots, block.head_dim, device=device, dtype=k.dtype)
                    v_cache = torch.zeros_like(k_cache)
                    for r, s in enumerate(states):
                        ln = s[0]
                        k_cache[r, :, :ln] = s[1][i][0]
                        v_cache[r, :, :ln] = s[1][i][1]
                    full_k = torch.where(write, k, k_cache)
                    full_v = torch.where(write, v, v_cache)
                    full_kv[i] = (full_k, full_v)
                    new_kv[i] = (k[:, :, 0], v[:, :, 0])
                else:
                    full_k, full_v = full_kv[block.kv_source]
                    q = apply_rope(q, position[:, None], self.inv_freq).to(full_v.dtype) if block.use_rope else q.to(full_v.dtype)
                if cs_new:
                    new_conv[i] = cs_new
                attended = sdpa_gqa(q, full_k, full_v, attn_mask=mask)
                hidden = hidden + block.projection(attended.transpose(1, 2).reshape(batch, 1, block.q_width))
                hidden = hidden + block.ffn(block.ffn_norm(hidden))
            else:
                normed = block.mixer_norm(hidden)
                u, v = block.in_proj(normed).chunk(2, dim=-1)
                prev_v = torch.stack([s[2][i]["v"] for s in states], dim=0)
                v_conv, next_v = _causal_dw_conv_with_tail(v, prev_v, block.dw_conv.weight)
                new_conv[i] = {"v": next_v}
                hidden = hidden + block.out_proj(F.silu(u) * v_conv)
                hidden = hidden + block.ffn(block.ffn_norm(hidden))

        logits = self.project_logits(hidden[:, 0], fast=use_fast).float()
        out_states = []
        for r, s in enumerate(states):
            kvs_r = {i: (torch.cat([s[1][i][0], new_kv[i][0][r, :, None]], dim=1),
                         torch.cat([s[1][i][1], new_kv[i][1][r, :, None]], dim=1))
                     for i in new_kv}
            convs_r = {i: {k: val[r] for k, val in d.items()} for i, d in new_conv.items()}
            out_states.append((s[0] + 1, kvs_r, convs_r))
        return logits, out_states

    # --- Batched lockstep prediction (`predict_zh.VimeLM`) ---

    @torch.inference_mode()
    def predict_prefill(self, contexts: list[list[int]], device):
        n = torch.tensor([len(c) for c in contexts], device=device)
        width = int(n.max())
        tokens = torch.tensor([c + [0] * (width - len(c)) for c in contexts], dtype=torch.long, device=device)
        positions = torch.arange(width, device=device)
        mask = ((positions[:, None] >= positions[None, :])[None] & (positions[None, :] < n[:, None])[:, None])[:, None]
        hidden = self._embed_at(tokens, positions)
        kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        conv_cache: dict[int, dict[str, torch.Tensor]] = {}
        for i, block in enumerate(self.blocks):
            if isinstance(block, ZhV3AttentionBlock):
                normed = block.attn_norm(hidden)
                q_raw, k_raw, v_raw = block._project_raw_qkv(normed)
                cs: dict[str, torch.Tensor] = {}
                if block.q_conv is not None:
                    w = block.qkv_conv_kernel - 1
                    cs["q"] = _extract_tail(q_raw, n, w)
                    q_raw = _causal_dw_conv(q_raw, block.q_conv.weight)
                q = q_raw.view(len(contexts), width, block.heads, block.head_dim)
                if block.query_norm is not None:
                    q = block.query_norm(q)
                q = q.transpose(1, 2)
                if block.owns_kv:
                    if block.k_conv is not None:
                        w = block.qkv_conv_kernel - 1
                        cs["k"] = _extract_tail(k_raw, n, w)
                        cs["v"] = _extract_tail(v_raw, n, w)
                        k_raw = _causal_dw_conv(k_raw, block.k_conv.weight)
                        v_raw = _causal_dw_conv(v_raw, block.v_conv.weight)
                    k = k_raw.view(len(contexts), width, block.kv_heads, block.head_dim)
                    if block.key_norm is not None:
                        k = block.key_norm(k)
                    k = k.transpose(1, 2)
                    v = v_raw.view(len(contexts), width, block.kv_heads, block.head_dim).transpose(1, 2)
                    if block.use_rope:
                        q = apply_rope(q, positions, self.inv_freq).to(v.dtype)
                        k = apply_rope(k, positions, self.inv_freq).to(v.dtype)
                    else:
                        q = q.to(v.dtype)
                        k = k.to(v.dtype)
                    kv_cache[i] = (k, v)
                else:
                    k, v = kv_cache[block.kv_source]
                    q = apply_rope(q, positions, self.inv_freq).to(v.dtype) if block.use_rope else q.to(v.dtype)
                if cs:
                    conv_cache[i] = cs
                attended = sdpa_gqa(q, k, v, attn_mask=mask)
                hidden = hidden + block.projection(attended.transpose(1, 2).reshape(len(contexts), width, block.q_width))
                hidden = hidden + block.ffn(block.ffn_norm(hidden))
            else:
                normed = block.mixer_norm(hidden)
                u, v = block.in_proj(normed).chunk(2, dim=-1)
                w = block.conv_kernel - 1
                conv_cache[i] = {"v": _extract_tail(v, n, w)}
                v_conv = _causal_dw_conv(v, block.dw_conv.weight)
                hidden = hidden + block.out_proj(F.silu(u) * v_conv)
                hidden = hidden + block.ffn(block.ffn_norm(hidden))
        last = hidden[torch.arange(len(contexts), device=device), n - 1]
        logprobs = self.project_logits(last, fast=False).float().log_softmax(-1)
        return {"kvs": kv_cache, "convs": conv_cache, "n": n}, logprobs

    @torch.inference_mode()
    def predict_extend(self, cache: dict, alive: list[int], tokens: torch.Tensor):
        device = tokens.device
        count, beams, size = tokens.shape
        step = max(1, QUERY_TOKENS // (beams * size))
        out = []
        for start in range(0, count, step):
            rows = torch.tensor(alive[start:start + step], device=device)
            part = tokens[start:start + step]
            batch = part.shape[0]
            n = cache["n"][rows]
            width = next(iter(cache["kvs"].values()))[0].shape[2] if cache["kvs"] else int(n.max())
            offsets = torch.arange(size, device=device)
            where = (n[:, None] + offsets).repeat(1, beams)
            hidden = self._embed_at(part.reshape(batch, beams * size), where)
            beam = torch.arange(beams, device=device).repeat_interleave(size)
            at = offsets.repeat(beams)
            own = (beam[:, None] == beam[None, :]) & (at[:, None] >= at[None, :])
            seen = torch.arange(width, device=device)[None, :] < n[:, None]
            mask = torch.cat([seen[:, None, :].expand(batch, beams * size, width),
                              own[None].expand(batch, -1, -1)], 2)[:, None]

            cur_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for i, block in enumerate(self.blocks):
                if isinstance(block, ZhV3AttentionBlock):
                    normed = block.attn_norm(hidden)
                    q_raw, k_raw, v_raw = block._project_raw_qkv(normed)
                    if block.q_conv is not None:
                        w = block.qkv_conv_kernel - 1
                        prev_q = cache["convs"][i]["q"][rows]
                        prev_q = prev_q.unsqueeze(1).expand(batch, beams, w, q_raw.shape[-1]).reshape(batch * beams, w, -1)
                        q_raw, _ = _causal_dw_conv_with_tail(q_raw.view(batch * beams, size, -1), prev_q, block.q_conv.weight)
                        q_raw = q_raw.reshape(batch, beams * size, -1)
                    q = q_raw.view(batch, beams * size, block.heads, block.head_dim)
                    if block.query_norm is not None:
                        q = block.query_norm(q)
                    q = q.transpose(1, 2)
                    if block.owns_kv:
                        if block.k_conv is not None:
                            w = block.qkv_conv_kernel - 1
                            prev_k = cache["convs"][i]["k"][rows]
                            prev_k = prev_k.unsqueeze(1).expand(batch, beams, w, k_raw.shape[-1]).reshape(batch * beams, w, -1)
                            prev_v = cache["convs"][i]["v"][rows]
                            prev_v = prev_v.unsqueeze(1).expand(batch, beams, w, v_raw.shape[-1]).reshape(batch * beams, w, -1)
                            k_raw, _ = _causal_dw_conv_with_tail(k_raw.view(batch * beams, size, -1), prev_k, block.k_conv.weight)
                            v_raw, _ = _causal_dw_conv_with_tail(v_raw.view(batch * beams, size, -1), prev_v, block.v_conv.weight)
                            k_raw = k_raw.reshape(batch, beams * size, -1)
                            v_raw = v_raw.reshape(batch, beams * size, -1)
                        k = k_raw.view(batch, beams * size, block.kv_heads, block.head_dim)
                        if block.key_norm is not None:
                            k = block.key_norm(k)
                        k = k.transpose(1, 2)
                        v = v_raw.view(batch, beams * size, block.kv_heads, block.head_dim).transpose(1, 2)
                        if block.use_rope:
                            q = apply_rope(q, where, self.inv_freq).to(v.dtype)
                            k = apply_rope(k, where, self.inv_freq).to(v.dtype)
                        else:
                            q = q.to(v.dtype)
                            k = k.to(v.dtype)
                        pk, pv = cache["kvs"][i][0][rows], cache["kvs"][i][1][rows]
                        full_k = torch.cat([pk, k], dim=2)
                        full_v = torch.cat([pv, v], dim=2)
                        cur_kv[i] = (full_k, full_v)
                    else:
                        full_k, full_v = cur_kv[block.kv_source]
                        q = apply_rope(q, where, self.inv_freq).to(full_v.dtype) if block.use_rope else q.to(full_v.dtype)
                    attended = sdpa_gqa(q, full_k, full_v, attn_mask=mask)
                    hidden = hidden + block.projection(attended.transpose(1, 2).reshape(batch, beams * size, block.q_width))
                    hidden = hidden + block.ffn(block.ffn_norm(hidden))
                else:
                    normed = block.mixer_norm(hidden)
                    u, v = block.in_proj(normed).chunk(2, dim=-1)
                    w = block.conv_kernel - 1
                    prev_v = cache["convs"][i]["v"][rows]
                    prev_v = prev_v.unsqueeze(1).expand(batch, beams, w, v.shape[-1]).reshape(batch * beams, w, -1)
                    v_conv, _ = _causal_dw_conv_with_tail(v.view(batch * beams, size, -1), prev_v, block.dw_conv.weight)
                    v_conv = v_conv.reshape(batch, beams * size, -1)
                    hidden = hidden + block.out_proj(F.silu(u) * v_conv)
                    hidden = hidden + block.ffn(block.ffn_norm(hidden))
            last = hidden.reshape(batch, beams, size, -1)[:, :, -1]
            out.append(self.project_logits(last, fast=False).float().log_softmax(-1))
        return torch.cat(out, dim=0)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def deployed_parameter_count(self) -> int:
        mtp_params = sum(p.numel() for p in self.mtp.parameters()) if self.mtp is not None else 0
        return self.parameter_count() - mtp_params

    def export_deployed_state_dict(self) -> tuple[dict, dict]:
        cfg_dict = asdict(self.config)
        cfg_dict["mtp_weight"] = 0.0
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("mtp.")}
        return state, cfg_dict

    def parameter_breakdown(self) -> dict[str, int]:
        emb_head = self.token_embedding.weight.numel()
        proj_emb = 0
        for attr in ("embed_up", "head_down", "head_norm", "fast_head_down", "fast_head_norm", "fast_norm"):
            mod = getattr(self, attr, None)
            if mod is not None:
                proj_emb += sum(p.numel() for p in mod.parameters())
        mtp_params = sum(p.numel() for p in self.mtp.parameters()) if self.mtp is not None else 0
        pos_emb = self.position_embedding.weight.numel() if self.position_embedding is not None else 0
        total = self.parameter_count()
        deployed_total = total - mtp_params
        return {
            "total": total,
            "deployed_total": deployed_total,
            "mtp_aux_discarded": mtp_params,
            "emb_head": emb_head,
            "pos_emb": pos_emb,
            "emb_head_adapters": proj_emb,
            "backbone": deployed_total - emb_head - proj_emb - pos_emb,
        }

    def configuration(self) -> dict:
        return asdict(self.config)


def parameter_count_for(config: ZhV3Config) -> int:
    with torch.device("meta"):
        return ZhV3Decoder(config).parameter_count()


def deployed_parameter_count_for(config: ZhV3Config) -> int:
    with torch.device("meta"):
        return ZhV3Decoder(config).deployed_parameter_count()


def _fake_quantize_tensor_b32(weight: torch.Tensor, block_size: int = 32, *, axis: int = 1) -> torch.Tensor:
    w = weight.detach().float()
    if w.ndim == 2 and axis == 0 and w.shape[0] % block_size == 0:
        blk = w.reshape(w.shape[0] // block_size, block_size, w.shape[1])
        scale = blk.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        q = torch.clamp(torch.round(blk / scale), -127.0, 127.0) * scale
        return q.reshape(w.shape)
    if w.ndim == 2 and w.shape[1] % block_size == 0:
        flat = w.reshape(-1, block_size)
        scale = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        q = torch.clamp(torch.round(flat / scale), -127.0, 127.0) * scale
        return q.reshape(w.shape)
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(flat / scale), -127.0, 127.0) * scale
    return q.reshape(w.shape)


@torch.no_grad()
def clone_fake_int8_b32(
    model: nn.Module, block_size: int = 32, *, quantize_conv: bool = True, axis: int = 1
) -> nn.Module:
    """Return an FP32 eval clone whose Linear/Embedding weights simulate linear_symmetric INT8 b32."""
    cloned = copy.deepcopy(model).float().eval()
    tied = (
        hasattr(cloned, "lm_head")
        and hasattr(cloned, "token_embedding")
        and cloned.lm_head.weight.data_ptr() == cloned.token_embedding.weight.data_ptr()
    )
    for name, mod in cloned.named_modules():
        if name == "mtp" or name.startswith("mtp."):
            continue
        if isinstance(mod, nn.Embedding):
            mod.weight.copy_(_fake_quantize_tensor_b32(mod.weight, block_size, axis=axis))
        elif isinstance(mod, nn.Linear):
            if tied and mod is cloned.lm_head:
                continue
            mod.weight.copy_(_fake_quantize_tensor_b32(mod.weight, block_size, axis=axis))
        elif isinstance(mod, nn.Conv1d) and quantize_conv:
            mod.weight.copy_(_fake_quantize_tensor_b32(mod.weight, block_size, axis=1))
    if tied:
        cloned.lm_head.weight = cloned.token_embedding.weight
    return cloned
