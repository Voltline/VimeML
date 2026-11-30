"""Looped Arch2 decoder for 20M architecture experiments.

Supports unshared Arch2 baselines and weight-tied core loops (strict cycle, relaxed LoRA
cycle, cache-adjacent repetition, and cross-loop KV cache sharing) with per-step RMSNorms
and gated prelude anchor injection. All inference helpers (`layer_qkv`, `step_*`, `exec_steps`)
keep exact numerical parity between `forward`, `forward_cached`, and batched/CUDA-graph search.
"""
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from vimeml.training.model_v2 import RMSNorm, token_loss
from vimeml.training.model_zh800m_arch2 import KVCacheArch2, sdpa_gqa

FORMAT = "vimeml_tiny_gpt_loop_arch2"
ARCHITECTURE = "tiny_gpt_loop_arch2"


@dataclass(frozen=True)
class LoopArch2Config:
    vocab_size: int = 12288
    context_length: int = 128
    d_model: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 992
    n_prelude: int = 1
    n_core: int = 8
    n_coda: int = 1
    n_loops: int = 2
    loop_schedule: str = "cycle"
    step_norm: bool = True
    input_injection: bool = True
    lora_rank: int = 0
    share_loop_kv: bool = False
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    def __post_init__(self):
        if (min(self.vocab_size, self.context_length, self.d_model, self.n_heads, self.n_kv_heads, self.d_ff) < 1
                or self.d_model % self.n_heads or self.n_heads % self.n_kv_heads):
            raise ValueError("loop arch2 needs positive dimensions, d_model divisible by heads, heads by KV heads")
        if (self.d_model // self.n_heads) % 2 or self.dropout != 0.0:
            raise ValueError("loop arch2 needs an even head_dim and dropout=0.0")
        if (min(self.n_prelude, self.n_core, self.n_coda) < 0 or self.n_prelude + self.n_core + self.n_coda < 1
                or self.n_loops < 1 or self.lora_rank < 0):
            raise ValueError("Invalid layer counts, n_loops, or lora_rank")
        if self.loop_schedule not in ("none", "cycle", "adjacent"):
            raise ValueError(f"Unknown loop_schedule {self.loop_schedule!r}")
        if self.n_core == 0 or self.n_loops == 1:
            if (self.loop_schedule != "none" or self.lora_rank != 0 or self.share_loop_kv
                    or self.input_injection):
                raise ValueError("Non-looped configs require loop_schedule='none', lora_rank=0, no kv-share/injection")
        elif self.loop_schedule == "none":
            raise ValueError("Looped configs (n_core > 0 and n_loops > 1) require loop_schedule 'cycle' or 'adjacent'")

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    @property
    def n_physical_layers(self):
        return self.n_prelude + self.n_core + self.n_coda

    @property
    def effective_layers(self):
        return self.n_prelude + self.n_core * self.n_loops + self.n_coda

    @property
    def n_layers(self):
        return self.effective_layers

    @property
    def kv_cache_layers(self):
        return self.n_physical_layers if self.share_loop_kv else self.effective_layers


@dataclass(frozen=True)
class ExecStep:
    kind: str
    block_idx: int
    loop_idx: int
    cache_slot: int
    writes_kv: bool
    captures_anchor: bool
    inject_idx: tuple[int, int] | None


def build_exec_steps(config: LoopArch2Config) -> tuple[ExecStep, ...]:
    steps = []
    slot = 0
    for i in range(config.n_prelude):
        steps.append(ExecStep(
            kind="prelude",
            block_idx=i,
            loop_idx=0,
            cache_slot=slot,
            writes_kv=True,
            captures_anchor=(i == config.n_prelude - 1),
            inject_idx=None,
        ))
        slot += 1

    if config.n_core > 0:
        core_slot_0: dict[int, int] = {}
        if config.loop_schedule == "none":
            order = [(i, 0) for i in range(config.n_core)]
        elif config.loop_schedule == "cycle":
            order = [(i, r) for r in range(config.n_loops) for i in range(config.n_core)]
        else:
            order = [(i, r) for i in range(config.n_core) for r in range(config.n_loops)]

        for i, r in order:
            if r == 0 or not config.share_loop_kv:
                cache_slot = slot
                slot += 1
                writes_kv = True
                if r == 0:
                    core_slot_0[i] = cache_slot
            else:
                cache_slot = core_slot_0[i]
                writes_kv = False
            inject_idx = (i, r - 1) if (config.input_injection and r >= 1) else None
            steps.append(ExecStep(
                kind="core",
                block_idx=i,
                loop_idx=r,
                cache_slot=cache_slot,
                writes_kv=writes_kv,
                captures_anchor=False,
                inject_idx=inject_idx,
            ))

    for i in range(config.n_coda):
        steps.append(ExecStep(
            kind="coda",
            block_idx=i,
            loop_idx=0,
            cache_slot=slot,
            writes_kv=True,
            captures_anchor=False,
            inject_idx=None,
        ))
        slot += 1

    assert slot == config.kv_cache_layers, (slot, config.kv_cache_layers)
    assert len(steps) == config.effective_layers, (len(steps), config.effective_layers)
    writes_seen = 0
    for s in steps:
        if s.writes_kv:
            assert s.cache_slot == writes_seen, (s.cache_slot, writes_seen)
            writes_seen += 1
    return tuple(steps)


def apply_rope(x, positions, inv_freq):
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


class LoRAAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)

    def forward(self, hidden):
        return self.up(self.down(hidden))


def _make_loras(in_features: int, out_features: int, n_steps: int, rank: int):
    if n_steps <= 1 or rank <= 0:
        return None
    return nn.ModuleList(LoRAAdapter(in_features, out_features, rank) for _ in range(n_steps - 1))


def _apply_linear(linear: nn.Linear, hidden: torch.Tensor, loras: nn.ModuleList | None, step_idx: int):
    base = linear(hidden)
    if step_idx == 0 or loras is None:
        return base
    return base + loras[step_idx - 1](hidden)


class LoopGQAttention(nn.Module):
    def __init__(self, config: LoopArch2Config, n_steps: int = 1, share_kv: bool = False):
        super().__init__()
        self.heads = config.n_heads
        self.kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.q_width = self.heads * self.head_dim
        self.kv_width = self.kv_heads * self.head_dim

        self.query = nn.Linear(config.d_model, self.q_width, bias=False)
        self.key = nn.Linear(config.d_model, self.kv_width, bias=False)
        self.value = nn.Linear(config.d_model, self.kv_width, bias=False)
        self.projection = nn.Linear(self.q_width, config.d_model, bias=False)

        norm_steps = n_steps if config.step_norm else 1
        kv_norm_steps = 1 if share_kv else norm_steps
        self.query_norms = nn.ModuleList(RMSNorm(self.head_dim, config.norm_eps) for _ in range(norm_steps))
        self.key_norms = nn.ModuleList(RMSNorm(self.head_dim, config.norm_eps) for _ in range(kv_norm_steps))

        rank = config.lora_rank
        self.q_loras = _make_loras(config.d_model, self.q_width, n_steps, rank)
        self.k_loras = None if share_kv else _make_loras(config.d_model, self.kv_width, n_steps, rank)
        self.v_loras = None if share_kv else _make_loras(config.d_model, self.kv_width, n_steps, rank)
        self.o_loras = _make_loras(self.q_width, config.d_model, n_steps, rank)

    def _qnorm(self, step_idx: int):
        return self.query_norms[min(step_idx, len(self.query_norms) - 1)]

    def _knorm(self, step_idx: int):
        return self.key_norms[min(step_idx, len(self.key_norms) - 1)]

    def qkv(self, hidden, positions, inv_freq, step_idx: int = 0):
        batch, time = hidden.shape[:2]
        q_raw = _apply_linear(self.query, hidden, self.q_loras, step_idx).view(batch, time, self.heads, self.head_dim)
        k_raw = _apply_linear(self.key, hidden, self.k_loras, step_idx).view(batch, time, self.kv_heads, self.head_dim)
        v_raw = _apply_linear(self.value, hidden, self.v_loras, step_idx).view(batch, time, self.kv_heads, self.head_dim)
        query = apply_rope(self._qnorm(step_idx)(q_raw).transpose(1, 2), positions, inv_freq)
        key = apply_rope(self._knorm(step_idx)(k_raw).transpose(1, 2), positions, inv_freq)
        value = v_raw.transpose(1, 2)
        return query.to(value.dtype), key.to(value.dtype), value

    def query_only(self, hidden, positions, inv_freq, step_idx: int):
        batch, time = hidden.shape[:2]
        q_raw = _apply_linear(self.query, hidden, self.q_loras, step_idx)
        q_normed = self._qnorm(step_idx)(q_raw.view(batch, time, self.heads, self.head_dim)).transpose(1, 2)
        return apply_rope(q_normed, positions, inv_freq).to(q_raw.dtype)

    def project(self, attended, step_idx: int = 0):
        batch, _, time, _ = attended.shape
        flat = attended.transpose(1, 2).reshape(batch, time, self.q_width)
        return _apply_linear(self.projection, flat, self.o_loras, step_idx)


class LoopSwiGLU(nn.Module):
    def __init__(self, config: LoopArch2Config, n_steps: int = 1):
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=False)
        rank = config.lora_rank
        self.gate_loras = _make_loras(config.d_model, config.d_ff, n_steps, rank)
        self.up_loras = _make_loras(config.d_model, config.d_ff, n_steps, rank)
        self.down_loras = _make_loras(config.d_ff, config.d_model, n_steps, rank)

    def forward(self, hidden, step_idx: int = 0):
        activated = (
            F.silu(_apply_linear(self.gate, hidden, self.gate_loras, step_idx))
            * _apply_linear(self.up, hidden, self.up_loras, step_idx)
        )
        return _apply_linear(self.down, activated, self.down_loras, step_idx)


class LoopArch2Block(nn.Module):
    def __init__(self, config: LoopArch2Config, n_steps: int = 1, share_kv: bool = False):
        super().__init__()
        norm_steps = n_steps if config.step_norm else 1
        self.attention_norms = nn.ModuleList(RMSNorm(config.d_model, config.norm_eps) for _ in range(norm_steps))
        self.attention = LoopGQAttention(config, n_steps=n_steps, share_kv=share_kv)
        self.ffn_norms = nn.ModuleList(RMSNorm(config.d_model, config.norm_eps) for _ in range(norm_steps))
        self.ffn = LoopSwiGLU(config, n_steps=n_steps)

    def attn_norm(self, hidden, step_idx: int = 0):
        return self.attention_norms[min(step_idx, len(self.attention_norms) - 1)](hidden)

    def post_norm(self, hidden, step_idx: int = 0):
        return self.ffn_norms[min(step_idx, len(self.ffn_norms) - 1)](hidden)


class LoopArch2Decoder(nn.Module):
    # Own eager forward (RoPE, no dropout/position embedding); not a TinyGPTV4 descendant.
    # fp32_evaluation swaps in type(model).forward instead of TinyGPTV4.forward.
    packed_training = True

    def __init__(self, config: LoopArch2Config = LoopArch2Config()):
        super().__init__()
        self.config = config
        self.exec_steps = build_exec_steps(config)
        self.kv_cache_layers = config.kv_cache_layers

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.prelude = nn.ModuleList(LoopArch2Block(config, n_steps=1, share_kv=False) for _ in range(config.n_prelude))
        self.core = nn.ModuleList(
            LoopArch2Block(config, n_steps=config.n_loops, share_kv=config.share_loop_kv)
            for _ in range(config.n_core)
        )
        self.coda = nn.ModuleList(LoopArch2Block(config, n_steps=1, share_kv=False) for _ in range(config.n_coda))
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.input_injection and config.n_core > 0 and config.n_loops > 1:
            self.inject_gates = nn.Parameter(torch.zeros(config.n_core, config.n_loops - 1, config.d_model))
        else:
            self.inject_gates = None

        inverse = config.rope_theta ** (-torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        self.register_buffer("inv_freq", inverse, persistent=False)

        self.apply(self._initialize)
        self.lm_head.weight = self.token_embedding.weight
        residual_std = 0.02 / math.sqrt(2 * config.effective_layers)
        for group in (self.prelude, self.core, self.coda):
            for block in group:
                nn.init.normal_(block.attention.projection.weight, std=residual_std)
                nn.init.normal_(block.ffn.down.weight, std=residual_std)
        for module in self.modules():
            if isinstance(module, LoRAAdapter):
                nn.init.normal_(module.down.weight, std=0.02)
                nn.init.zeros_(module.up.weight)
        if self.inject_gates is not None:
            nn.init.zeros_(self.inject_gates)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def block_for(self, step: ExecStep) -> LoopArch2Block:
        if step.kind == "prelude":
            return self.prelude[step.block_idx]
        if step.kind == "core":
            return self.core[step.block_idx]
        return self.coda[step.block_idx]

    def embed(self, tokens, positions=None):
        return self.token_embedding(tokens)

    def step_prepare(self, step: ExecStep, hidden: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        if step.inject_idx is not None:
            gate = torch.tanh(self.inject_gates[step.inject_idx]).to(hidden.dtype)
            return hidden + gate * anchor
        return hidden

    def step_qkv(self, step: ExecStep, hidden: torch.Tensor, positions: torch.Tensor, kv_dtype=None):
        block = self.block_for(step)
        normed = block.attn_norm(hidden, step.loop_idx)
        if step.writes_kv:
            return block.attention.qkv(normed, positions, self.inv_freq, step.loop_idx)
        query = block.attention.query_only(normed, positions, self.inv_freq, step.loop_idx)
        if kv_dtype is not None:
            query = query.to(kv_dtype)
        return query, None, None

    def step_finish(self, step: ExecStep, hidden: torch.Tensor, attended: torch.Tensor, anchor: torch.Tensor):
        block = self.block_for(step)
        hidden = hidden + block.attention.project(attended, step.loop_idx)
        hidden = hidden + block.ffn(block.post_norm(hidden, step.loop_idx), step.loop_idx)
        if step.captures_anchor:
            anchor = hidden
        return hidden, anchor

    def positions_for(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.config.context_length:
            raise ValueError("Expected [batch, time] input within model context")
        return torch.arange(input_ids.shape[1], device=input_ids.device)

    def hidden_states(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self.token_embedding(input_ids)
        anchor = hidden
        if not self.config.share_loop_kv:
            for step in self.exec_steps:
                hidden = self.step_prepare(step, hidden, anchor)
                query, key, value = self.step_qkv(step, hidden, positions)
                attended = sdpa_gqa(query, key, value, is_causal=True)
                hidden, anchor = self.step_finish(step, hidden, attended, anchor)
            return self.final_norm(hidden)
        k_slots: list[torch.Tensor] = []
        v_slots: list[torch.Tensor] = []
        for step in self.exec_steps:
            hidden = self.step_prepare(step, hidden, anchor)
            if step.writes_kv:
                query, key, value = self.step_qkv(step, hidden, positions)
                k_slots.append(key)
                v_slots.append(value)
            else:
                key, value = k_slots[step.cache_slot], v_slots[step.cache_slot]
                query, _, _ = self.step_qkv(step, hidden, positions, kv_dtype=key.dtype)
            attended = sdpa_gqa(query, key, value, is_causal=True)
            hidden, anchor = self.step_finish(step, hidden, attended, anchor)
        return self.final_norm(hidden)

    def forward(self, input_ids, labels=None, token_weights=None):
        hidden = self.hidden_states(input_ids, self.positions_for(input_ids))
        if labels is None:
            return self.lm_head(hidden)
        return token_loss(self.lm_head, hidden, input_ids, labels, token_weights)

    def compile_backbone(self):
        compiled = torch.compile(self.hidden_states, fullgraph=True, dynamic=True)

        def forward(module, input_ids, labels=None, token_weights=None):
            hidden = compiled(input_ids, module.positions_for(input_ids))
            if labels is None:
                return module.lm_head(hidden)
            return token_loss(module.lm_head, hidden, input_ids, labels, token_weights)

        self.forward = MethodType(forward, self)
        return {
            "implementation": "torch.compile full hidden stack; eager valid-token head and CE",
            "dynamic_shapes": True,
            "state_dict_unchanged": True,
            "checkpoint_inference": "Plain LoopArch2Decoder",
        }

    def new_cache(self, batch_size: int = 1) -> KVCacheArch2:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Positive integer cache batch required")
        c = self.config
        shape = (self.kv_cache_layers, batch_size, c.n_kv_heads, c.context_length, c.head_dim)
        device = self.token_embedding.weight.device
        return KVCacheArch2(torch.zeros(shape, device=device), torch.zeros(shape, device=device))

    @torch.inference_mode()
    def forward_cached(self, input_ids: torch.Tensor, cache: KVCacheArch2) -> torch.Tensor:
        if self.training or self.token_embedding.weight.dtype != torch.float32:
            raise ValueError("KV path requires eval mode and FP32 weights")
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer [batch, time] tokens")
        c = self.config
        batch, size = input_ids.shape
        expected = (self.kv_cache_layers, batch, c.n_kv_heads, c.context_length, c.head_dim)
        if cache.key.shape != expected or size < 1 or cache.length + size > c.context_length:
            raise ValueError("Invalid KV cache or context overflow")
        if int(input_ids.min()) < 0 or int(input_ids.max()) >= c.vocab_size:
            raise ValueError("Token outside vocabulary")
        start, end = cache.length, cache.length + size
        positions = torch.arange(start, end, device=input_ids.device)
        causal = positions[:, None] >= torch.arange(end, device=input_ids.device)[None, :]
        hidden = self.token_embedding(input_ids)
        anchor = hidden
        for step in self.exec_steps:
            hidden = self.step_prepare(step, hidden, anchor)
            slot = step.cache_slot
            if step.writes_kv:
                query, key, value = self.step_qkv(step, hidden, positions)
                cache.key[slot, :, :, start:end].copy_(key)
                cache.value[slot, :, :, start:end].copy_(value)
            else:
                query, _, _ = self.step_qkv(step, hidden, positions, kv_dtype=cache.key.dtype)
            attended = sdpa_gqa(query, cache.key[slot, :, :, :end], cache.value[slot, :, :, :end], attn_mask=causal)
            hidden, anchor = self.step_finish(step, hidden, attended, anchor)
        cache.length = end
        return self.lm_head(self.final_norm(hidden))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def configuration(self) -> dict:
        return asdict(self.config)


def parameter_count_for(config: LoopArch2Config) -> int:
    with torch.device("meta"):
        return LoopArch2Decoder(config).parameter_count()
