"""Packed 1-D varlen training path for Arch2 decoders with fused Triton operators."""
import math
import queue
import threading
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from vimeml.training import model_zh800m_arch2 as A
from vimeml.training.data import SentenceWindowDataset
from vimeml.training.data_mixture import JoinedPrefixWindows, MixtureWindowDataset
from vimeml.training.train import amp_context

DEFAULT_MAX_PASS_TOKENS = 81920
DEFAULT_BUCKET_STEP = 2048
VARLEN_BLOCK_SIZE = 64


# ---------------------------------------------------------------------------
# Varlen Tile & Bucket Helpers
# ---------------------------------------------------------------------------

def pad_chunks_limit(pad: int, limit: int = 512) -> list[int]:
    """Split tail padding into chunks no larger than `limit`."""
    if pad <= 0:
        return []
    q, r = divmod(int(pad), limit)
    return [limit] * q + ([r] if r else [])


def build_varlen_tiles_from_lens_cpu(
    seg_lens: torch.Tensor, block_size: int = VARLEN_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (tile_seg, tile_off) from 1-D segment lengths on CPU without loops."""
    seg_lens = seg_lens.to(dtype=torch.int32, device="cpu")
    pos_mask = seg_lens > 0
    if not bool(pos_mask.all()):
        seg_ids = torch.arange(seg_lens.numel(), dtype=torch.int32)[pos_mask]
        seg_lens = seg_lens[pos_mask]
    else:
        seg_ids = torch.arange(seg_lens.numel(), dtype=torch.int32)
    if seg_lens.numel() == 0:
        z = torch.zeros(0, dtype=torch.int32)
        return z, z
    n_tiles = (seg_lens + (block_size - 1)) // block_size
    total_tiles = int(n_tiles.sum().item())
    tile_seg = torch.repeat_interleave(seg_ids, n_tiles)
    cum_tiles = torch.cumsum(n_tiles, 0, dtype=torch.int32)
    starts = cum_tiles - n_tiles
    tile_off = (torch.arange(total_tiles, dtype=torch.int32) - torch.repeat_interleave(starts, n_tiles)) * block_size
    return tile_seg, tile_off


def make_active_buckets(max_pass_tokens: int, bucket_step: int = DEFAULT_BUCKET_STEP) -> list[int]:
    """Build sorted padded sequence length buckets up to `max_pass_tokens`."""
    if max_pass_tokens < bucket_step or max_pass_tokens % bucket_step != 0:
        raise ValueError(f"max_pass_tokens ({max_pass_tokens}) must be a multiple of bucket_step ({bucket_step})")
    if bucket_step == 2048:
        buckets = list(range(2048, min(65536, max_pass_tokens) + 1, 2048))
        if max_pass_tokens > 65536:
            if (max_pass_tokens - 65536) % 4096 != 0:
                raise ValueError("max_pass_tokens > 65536 must be divisible by 4096")
            buckets += list(range(69632, max_pass_tokens + 1, 4096))
        return buckets
    return list(range(bucket_step, max_pass_tokens + 1, bucket_step))


def ceil_bucket(n: int, buckets: list[int]) -> int:
    for b in buckets:
        if n <= b:
            return b
    raise ValueError(f"Token count {n} exceeds largest bucket {buckets[-1]}")


# ---------------------------------------------------------------------------
# Triton Kernels & Opaque Autograd CustomOps
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _varlen_gqa_fwd_kernel(
        Q, K, V, Out, LSE,
        CU, TILE_SEG, TILE_OFF,
        stride_qt, stride_qh,
        stride_kt, stride_kh,
        stride_vt, stride_vh,
        stride_ot, stride_oh,
        stride_lh,
        sm_scale,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GROUP_SIZE

        seg = tl.load(TILE_SEG + pid_m)
        q_local0 = tl.load(TILE_OFF + pid_m)
        s_start = tl.load(CU + seg)
        s_end = tl.load(CU + seg + 1)
        seg_len = s_end - s_start

        offs_m = q_local0 + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        q_mask = offs_m < seg_len
        q_ptrs = Q + (s_start + offs_m[:, None]) * stride_qt + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

        qk_scale = sm_scale * 1.4426950408889634
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        max_k = tl.minimum(seg_len, q_local0 + BLOCK_M)
        k_base = K + kv_h * stride_kh
        v_base = V + kv_h * stride_vh

        for start_n in range(0, max_k, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_mask = offs_n < seg_len
            kt_ptrs = k_base + (s_start + offs_n[None, :]) * stride_kt + offs_d[:, None]
            kT = tl.load(kt_ptrs, mask=k_mask[None, :], other=0.0)

            qk = tl.dot(q, kT) * qk_scale
            causal = (offs_n[None, :] <= offs_m[:, None]) & k_mask[None, :]
            qk = tl.where(causal, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(tl.where(m_ij[:, None] > -1e30, qk - m_ij[:, None], -float("inf")))
            alpha = tl.math.exp2(tl.where(m_ij > -1e30, m_i - m_ij, 0.0))
            l_ij = tl.sum(p, 1)

            v_ptrs = v_base + (s_start + offs_n[:, None]) * stride_vt + offs_d[None, :]
            v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + l_ij
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out = (acc * inv_l[:, None]).to(Out.dtype.element_ty)
        o_ptrs = Out + (s_start + offs_m[:, None]) * stride_ot + pid_h * stride_oh + offs_d[None, :]
        tl.store(o_ptrs, out, mask=q_mask[:, None])

        lse_val = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -1e30)
        lse_ptrs = LSE + pid_h * stride_lh + (s_start + offs_m)
        tl.store(lse_ptrs, lse_val, mask=q_mask)

    @triton.jit
    def _varlen_bwd_prep_kernel(
        O, DO, Delta,
        stride_ot, stride_oh,
        stride_dt, stride_dh,
        stride_lh,
        Total_T,
        BLOCK_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_t = offs_t < Total_T
        o = tl.load(O + offs_t[:, None] * stride_ot + pid_h * stride_oh + offs_d[None, :],
                    mask=mask_t[:, None], other=0.0).to(tl.float32)
        do = tl.load(DO + offs_t[:, None] * stride_dt + pid_h * stride_dh + offs_d[None, :],
                     mask=mask_t[:, None], other=0.0).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(Delta + pid_h * stride_lh + offs_t, delta, mask=mask_t)

    @triton.jit
    def _varlen_gqa_bwd_dq_kernel(
        Q, K, V, DO, LSE, Delta, DQ,
        CU, TILE_SEG, TILE_OFF,
        stride_qt, stride_qh,
        stride_kt, stride_kh,
        stride_vt, stride_vh,
        stride_dt, stride_dh,
        stride_dqt, stride_dqh,
        stride_lh,
        sm_scale,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GROUP_SIZE

        seg = tl.load(TILE_SEG + pid_m)
        q_local0 = tl.load(TILE_OFF + pid_m)
        s_start = tl.load(CU + seg)
        s_end = tl.load(CU + seg + 1)
        seg_len = s_end - s_start

        offs_m = q_local0 + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        q_mask = offs_m < seg_len

        q = tl.load(Q + (s_start + offs_m[:, None]) * stride_qt + pid_h * stride_qh + offs_d[None, :],
                    mask=q_mask[:, None], other=0.0)
        do = tl.load(DO + (s_start + offs_m[:, None]) * stride_dt + pid_h * stride_dh + offs_d[None, :],
                     mask=q_mask[:, None], other=0.0)
        lse = tl.load(LSE + pid_h * stride_lh + s_start + offs_m, mask=q_mask, other=0.0)
        delta = tl.load(Delta + pid_h * stride_lh + s_start + offs_m, mask=q_mask, other=0.0)

        qk_scale = sm_scale * 1.4426950408889634
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        max_k = tl.minimum(seg_len, q_local0 + BLOCK_M)
        k_base = K + kv_h * stride_kh
        v_base = V + kv_h * stride_vh

        for start_n in range(0, max_k, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_mask = offs_n < seg_len
            kT = tl.load(k_base + (s_start + offs_n[None, :]) * stride_kt + offs_d[:, None],
                         mask=k_mask[None, :], other=0.0)
            vT = tl.load(v_base + (s_start + offs_n[None, :]) * stride_vt + offs_d[:, None],
                         mask=k_mask[None, :], other=0.0)

            qk = tl.dot(q, kT) * qk_scale
            causal = (offs_n[None, :] <= offs_m[:, None]) & q_mask[:, None] & k_mask[None, :]
            p = tl.math.exp2(tl.where(causal, qk - lse[:, None], -float("inf")))

            dp = tl.dot(do, vT)
            ds = p * (dp - delta[:, None])
            k = tl.trans(kT)
            dq += tl.dot(ds.to(k.dtype), k) * sm_scale

        tl.store(
            DQ + (s_start + offs_m[:, None]) * stride_dqt + pid_h * stride_dqh + offs_d[None, :],
            dq.to(DQ.dtype.element_ty),
            mask=q_mask[:, None],
        )

    @triton.jit
    def _varlen_gqa_bwd_dkdv_kernel(
        Q, K, V, DO, LSE, Delta, DK, DV,
        CU, TILE_SEG, TILE_OFF,
        stride_qt, stride_qh,
        stride_kt, stride_kh,
        stride_vt, stride_vh,
        stride_dt, stride_dh,
        stride_dkt, stride_dkh,
        stride_dvt, stride_dvh,
        stride_lh,
        sm_scale,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        kv_h = tl.program_id(1)

        seg = tl.load(TILE_SEG + pid_n)
        k_local0 = tl.load(TILE_OFF + pid_n)
        s_start = tl.load(CU + seg)
        s_end = tl.load(CU + seg + 1)
        seg_len = s_end - s_start

        offs_n = k_local0 + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        k_mask = offs_n < seg_len

        kT = tl.load(K + (s_start + offs_n[None, :]) * stride_kt + kv_h * stride_kh + offs_d[:, None],
                     mask=k_mask[None, :], other=0.0)
        vT = tl.load(V + (s_start + offs_n[None, :]) * stride_vt + kv_h * stride_vh + offs_d[:, None],
                     mask=k_mask[None, :], other=0.0)

        qk_scale = sm_scale * 1.4426950408889634
        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        q_start_aligned = (k_local0 // BLOCK_M) * BLOCK_M
        for g in tl.static_range(0, GROUP_SIZE):
            qh = kv_h * GROUP_SIZE + g
            q_base = Q + qh * stride_qh
            do_base = DO + qh * stride_dh
            for start_m in range(q_start_aligned, seg_len, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                q_mask = offs_m < seg_len
                q = tl.load(q_base + (s_start + offs_m[:, None]) * stride_qt + offs_d[None, :],
                            mask=q_mask[:, None], other=0.0)
                do = tl.load(do_base + (s_start + offs_m[:, None]) * stride_dt + offs_d[None, :],
                             mask=q_mask[:, None], other=0.0)
                lse = tl.load(LSE + qh * stride_lh + s_start + offs_m, mask=q_mask, other=0.0)
                delta = tl.load(Delta + qh * stride_lh + s_start + offs_m, mask=q_mask, other=0.0)

                qk = tl.dot(q, kT) * qk_scale
                causal = (offs_n[None, :] <= offs_m[:, None]) & q_mask[:, None] & k_mask[None, :]
                p = tl.math.exp2(tl.where(causal, qk - lse[:, None], -float("inf")))

                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dp = tl.dot(do, vT)
                ds = p * (dp - delta[:, None])
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q) * sm_scale

        tl.store(DK + (s_start + offs_n[:, None]) * stride_dkt + kv_h * stride_dkh + offs_d[None, :],
                 dk.to(DK.dtype.element_ty), mask=k_mask[:, None])
        tl.store(DV + (s_start + offs_n[:, None]) * stride_dvt + kv_h * stride_dvh + offs_d[None, :],
                 dv.to(DV.dtype.element_ty), mask=k_mask[:, None])

    @torch.library.custom_op("vimeml_arch2::triton_varlen_gqa", mutates_args=())
    def triton_varlen_gqa_op(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        cu: torch.Tensor, tile_seg: torch.Tensor, tile_off: torch.Tensor, block_size: int = VARLEN_BLOCK_SIZE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        T, H, D = q.shape
        KV_H = k.shape[1]
        group = H // KV_H
        out = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
        lse = torch.full((H, T), -1e30, dtype=torch.float32, device=q.device)
        sm_scale = 1.0 / math.sqrt(D)
        n_tiles = tile_seg.shape[0]
        if n_tiles > 0:
            _varlen_gqa_fwd_kernel[(n_tiles, H)](
                q, k, v, out, lse,
                cu, tile_seg, tile_off,
                q.stride(0), q.stride(1),
                k.stride(0), k.stride(1),
                v.stride(0), v.stride(1),
                out.stride(0), out.stride(1),
                lse.stride(0),
                sm_scale,
                GROUP_SIZE=group,
                BLOCK_M=block_size,
                BLOCK_N=block_size,
                HEAD_DIM=D,
                num_warps=4,
                num_stages=2,
            )
        return out, lse

    @triton_varlen_gqa_op.register_fake
    def _(q, k, v, cu, tile_seg, tile_off, block_size=VARLEN_BLOCK_SIZE):
        return (
            torch.empty(q.shape, dtype=q.dtype, device=q.device),
            torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device),
        )

    @torch.library.custom_op("vimeml_arch2::triton_varlen_gqa_bwd", mutates_args=())
    def triton_varlen_gqa_bwd_op(
        grad_out: torch.Tensor,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        out: torch.Tensor, lse: torch.Tensor,
        cu: torch.Tensor, tile_seg: torch.Tensor, tile_off: torch.Tensor,
        block_size: int = VARLEN_BLOCK_SIZE,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        grad_out = grad_out.contiguous()
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        T, H, D = q.shape
        KV_H = k.shape[1]
        group = H // KV_H
        sm_scale = 1.0 / math.sqrt(D)
        delta = torch.zeros((H, T), dtype=torch.float32, device=q.device)
        dq = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
        dk = torch.zeros(k.shape, dtype=k.dtype, device=k.device)
        dv = torch.zeros(v.shape, dtype=v.dtype, device=v.device)
        if T > 0 and tile_seg.shape[0] > 0:
            BLOCK_T = 64
            _varlen_bwd_prep_kernel[(triton.cdiv(T, BLOCK_T), H)](
                out, grad_out, delta,
                out.stride(0), out.stride(1),
                grad_out.stride(0), grad_out.stride(1),
                delta.stride(0),
                T,
                BLOCK_T=BLOCK_T,
                HEAD_DIM=D,
                num_warps=4,
            )
            n_tiles = tile_seg.shape[0]
            _varlen_gqa_bwd_dq_kernel[(n_tiles, H)](
                q, k, v, grad_out, lse, delta, dq,
                cu, tile_seg, tile_off,
                q.stride(0), q.stride(1),
                k.stride(0), k.stride(1),
                v.stride(0), v.stride(1),
                grad_out.stride(0), grad_out.stride(1),
                dq.stride(0), dq.stride(1),
                lse.stride(0),
                sm_scale,
                GROUP_SIZE=group,
                BLOCK_M=block_size,
                BLOCK_N=block_size,
                HEAD_DIM=D,
                num_warps=4,
                num_stages=2,
            )
            _varlen_gqa_bwd_dkdv_kernel[(n_tiles, KV_H)](
                q, k, v, grad_out, lse, delta, dk, dv,
                cu, tile_seg, tile_off,
                q.stride(0), q.stride(1),
                k.stride(0), k.stride(1),
                v.stride(0), v.stride(1),
                grad_out.stride(0), grad_out.stride(1),
                dk.stride(0), dk.stride(1),
                dv.stride(0), dv.stride(1),
                lse.stride(0),
                sm_scale,
                GROUP_SIZE=group,
                BLOCK_M=block_size,
                BLOCK_N=block_size,
                HEAD_DIM=D,
                num_warps=4,
                num_stages=2,
            )
        return dq, dk, dv

    @triton_varlen_gqa_bwd_op.register_fake
    def _(grad_out, q, k, v, out, lse, cu, tile_seg, tile_off, block_size=VARLEN_BLOCK_SIZE):
        return (
            torch.empty(q.shape, dtype=q.dtype, device=q.device),
            torch.empty(k.shape, dtype=k.dtype, device=k.device),
            torch.empty(v.shape, dtype=v.dtype, device=v.device),
        )

    def _triton_varlen_setup(ctx, inputs, output):
        q, k, v, cu, tile_seg, tile_off, block_size = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse, cu, tile_seg, tile_off)
        ctx.block_size = block_size

    def _triton_varlen_bwd(ctx, grad_out, grad_lse):
        q, k, v, out, lse, cu, tile_seg, tile_off = ctx.saved_tensors
        dq, dk, dv = triton_varlen_gqa_bwd_op(
            grad_out, q, k, v, out, lse, cu, tile_seg, tile_off, ctx.block_size,
        )
        return dq, dk, dv, None, None, None, None

    triton_varlen_gqa_op.register_autograd(_triton_varlen_bwd, setup_context=_triton_varlen_setup)

    @triton.jit
    def _swiglu_fwd_kernel(
        GU, OUT, M,
        D_FF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < D_FF)
        row_in = offs_m[:, None] * (2 * D_FF)
        g = tl.load(GU + row_in + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU + row_in + D_FF + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        y = (g * sig * u).to(tl.bfloat16)
        tl.store(OUT + offs_m[:, None] * D_FF + offs_n[None, :], y, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        DY, GU, DGU, M,
        D_FF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < D_FF)
        row_in = offs_m[:, None] * (2 * D_FF)
        dy = tl.load(DY + offs_m[:, None] * D_FF + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        g = tl.load(GU + row_in + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU + row_in + D_FF + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        du = (dy * g * sig).to(tl.bfloat16)
        dg = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(tl.bfloat16)
        tl.store(DGU + row_in + offs_n[None, :], dg, mask=mask)
        tl.store(DGU + row_in + D_FF + offs_n[None, :], du, mask=mask)

    @torch.library.custom_op("vimeml_arch2::swiglu_gate_up", mutates_args=())
    def swiglu_gate_up_op(gu: torch.Tensor) -> torch.Tensor:
        gu_c = gu.contiguous()
        d_ff = gu_c.shape[-1] // 2
        if gu_c.shape[-1] != 2 * d_ff or d_ff < 1:
            raise ValueError(f"Expected last dimension 2 * d_ff, got {gu_c.shape[-1]}")
        M = gu_c.numel() // (2 * d_ff)
        out = torch.empty((*gu_c.shape[:-1], d_ff), dtype=torch.bfloat16, device=gu_c.device)
        if M > 0:
            block_n = min(512, triton.next_power_of_2(max(16, d_ff)))
            grid = (triton.cdiv(M, 4), triton.cdiv(d_ff, block_n))
            _swiglu_fwd_kernel[grid](gu_c, out, M, D_FF=d_ff, BLOCK_M=4, BLOCK_N=block_n, num_warps=4)
        return out

    @swiglu_gate_up_op.register_fake
    def _(gu):
        d_ff = gu.shape[-1] // 2
        return torch.empty((*gu.shape[:-1], d_ff), dtype=torch.bfloat16, device=gu.device)

    @torch.library.custom_op("vimeml_arch2::swiglu_gate_up_bwd", mutates_args=())
    def swiglu_gate_up_bwd_op(dy: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
        dy_c = dy.contiguous()
        gu_c = gu.contiguous()
        d_ff = gu_c.shape[-1] // 2
        M = gu_c.numel() // (2 * d_ff)
        dgu = torch.empty_like(gu_c)
        if M > 0:
            block_n = min(512, triton.next_power_of_2(max(16, d_ff)))
            grid = (triton.cdiv(M, 4), triton.cdiv(d_ff, block_n))
            _swiglu_bwd_kernel[grid](dy_c, gu_c, dgu, M, D_FF=d_ff, BLOCK_M=4, BLOCK_N=block_n, num_warps=4)
        return dgu

    @swiglu_gate_up_bwd_op.register_fake
    def _(dy, gu):
        return torch.empty_like(gu)

    def _swiglu_setup(ctx, inputs, output):
        (gu,) = inputs
        ctx.save_for_backward(gu)

    def _swiglu_bwd(ctx, grad_out):
        (gu,) = ctx.saved_tensors
        return swiglu_gate_up_bwd_op(grad_out, gu)

    swiglu_gate_up_op.register_autograd(_swiglu_bwd, setup_context=_swiglu_setup)

    @triton.jit
    def _rmsnorm_bf16_fwd_kernel(
        X, W, Y, RSTD, M, eps,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        cmask = cols < D
        w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
        base_row = pid.to(tl.int64) * ROWS_PER_CTA
        for r in range(ROWS_PER_CTA):
            row = base_row + r
            row_ok = row < M
            rmask = cmask & row_ok
            off = row * D + cols.to(tl.int64)
            xv = tl.load(X + off, mask=rmask, other=0.0).to(tl.float32)
            rs = tl.rsqrt(tl.sum(xv * xv, axis=0) * (1.0 / D) + eps)
            tl.store(RSTD + row, rs, mask=row_ok)
            yv = (xv * rs * w).to(tl.bfloat16)
            tl.store(Y + off, yv, mask=rmask)

    @triton.jit
    def _rmsnorm_bf16_bwd_kernel(
        DY, X, W, RSTD, DX, DW_PART, M, n_progs,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        cmask = cols < D
        w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        row = pid
        while row < M:
            row_i64 = row.to(tl.int64)
            off = row_i64 * D + cols.to(tl.int64)
            xv = tl.load(X + off, mask=cmask, other=0.0).to(tl.float32)
            dyv = tl.load(DY + off, mask=cmask, other=0.0).to(tl.float32)
            rs = tl.load(RSTD + row_i64).to(tl.float32)
            x_hat = xv * rs
            dw_acc += dyv * x_hat
            wdy = dyv * w
            c1 = tl.sum(wdy * x_hat, axis=0) * (1.0 / D)
            dxv = (wdy - x_hat * c1) * rs
            tl.store(DX + off, dxv, mask=cmask)
            row += n_progs
        tl.store(DW_PART + pid.to(tl.int64) * D + cols.to(tl.int64), dw_acc, mask=cmask)

    @torch.library.custom_op("vimeml_arch2::rmsnorm_bf16", mutates_args=())
    def rmsnorm_bf16_op(
        x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        D = x_c.shape[-1]
        M = x_c.numel() // D
        y = torch.empty(x_c.shape, dtype=torch.bfloat16, device=x_c.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=x_c.device)
        if M > 0:
            block_n = triton.next_power_of_2(max(16, D))
            warps = 8 if block_n >= 1024 else 4
            grid = (triton.cdiv(M, 4),)
            _rmsnorm_bf16_fwd_kernel[grid](
                x_c, w_c, y, rstd, M, float(eps),
                D=D, BLOCK_N=block_n, ROWS_PER_CTA=4, num_warps=warps,
            )
        return y, rstd

    @rmsnorm_bf16_op.register_fake
    def _(x, weight, eps=1e-5):
        M = x.numel() // x.shape[-1]
        return (
            torch.empty(x.shape, dtype=torch.bfloat16, device=x.device),
            torch.empty((M,), dtype=torch.float32, device=x.device),
        )

    @torch.library.custom_op("vimeml_arch2::rmsnorm_bf16_bwd", mutates_args=())
    def rmsnorm_bf16_bwd_op(
        dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dy_c = dy.contiguous()
        x_c = x.contiguous()
        w_c = weight.contiguous()
        rstd_c = rstd.contiguous()
        D = x_c.shape[-1]
        M = x_c.numel() // D
        dx = torch.empty(x_c.shape, dtype=torch.float32, device=x_c.device)
        if M == 0:
            return dx, torch.zeros_like(w_c, dtype=torch.float32)
        block_n = triton.next_power_of_2(max(16, D))
        warps = 8 if block_n >= 1024 else 4
        n_progs = min(512, max(1, M))
        dw_part = torch.empty((n_progs, D), dtype=torch.float32, device=x_c.device)
        _rmsnorm_bf16_bwd_kernel[(n_progs,)](
            dy_c, x_c, w_c, rstd_c, dx, dw_part, M, n_progs,
            D=D, BLOCK_N=block_n, num_warps=warps,
        )
        return dx, dw_part.sum(dim=0)

    @rmsnorm_bf16_bwd_op.register_fake
    def _(dy, x, weight, rstd):
        return (
            torch.empty(x.shape, dtype=torch.float32, device=x.device),
            torch.empty(weight.shape, dtype=torch.float32, device=weight.device),
        )

    def _rmsnorm_setup(ctx, inputs, output):
        x, weight, _ = inputs
        _, rstd = output
        ctx.save_for_backward(x, weight, rstd)

    def _rmsnorm_bwd(ctx, grad_y, grad_rstd):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = rmsnorm_bf16_bwd_op(grad_y, x, weight, rstd)
        return dx, dw, None

    rmsnorm_bf16_op.register_autograd(_rmsnorm_bwd, setup_context=_rmsnorm_setup)

    @triton.jit
    def _qk_rmsnorm_rope_fwd_kernel(
        QKV, QW, KW, COS, SIN, Q_OUT, K_OUT, RSTD_QK, T, eps,
        N_Q: tl.constexpr,
        TOTAL_H: tl.constexpr,
        Q_DIM: tl.constexpr,
        KV_DIM: tl.constexpr,
        QKV_DIM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        h = tl.program_id(1)
        rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        rmask = rows < T
        d_half = tl.arange(0, HALF_DIM)
        rows_i64 = rows.to(tl.int64)

        if h < N_Q:
            w0 = tl.load(QW + d_half).to(tl.float32)
            w1 = tl.load(QW + HALF_DIM + d_half).to(tl.float32)
        else:
            w0 = tl.load(KW + d_half).to(tl.float32)
            w1 = tl.load(KW + HALF_DIM + d_half).to(tl.float32)

        col_off = h * HEAD_DIM
        base_in = rows_i64[:, None] * QKV_DIM + col_off
        x0 = tl.load(QKV + base_in + d_half[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(QKV + base_in + HALF_DIM + d_half[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) * (1.0 / HEAD_DIM) + eps)
        tl.store(RSTD_QK + rows_i64 * TOTAL_H + h, rstd, mask=rmask)

        xh0_bf = (x0 * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        xh1_bf = (x1 * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        n0 = xh0_bf * w0[None, :]
        n1 = xh1_bf * w1[None, :]

        base_trig = rows_i64[:, None] * HALF_DIM + d_half[None, :]
        c = tl.load(COS + base_trig, mask=rmask[:, None], other=0.0).to(tl.float32)
        s = tl.load(SIN + base_trig, mask=rmask[:, None], other=0.0).to(tl.float32)
        y0 = (n0 * c - n1 * s).to(tl.bfloat16)
        y1 = (n1 * c + n0 * s).to(tl.bfloat16)

        if h < N_Q:
            base_q = rows_i64[:, None] * Q_DIM + h * HEAD_DIM
            tl.store(Q_OUT + base_q + d_half[None, :], y0, mask=rmask[:, None])
            tl.store(Q_OUT + base_q + HALF_DIM + d_half[None, :], y1, mask=rmask[:, None])
        else:
            kh = h - N_Q
            base_k = rows_i64[:, None] * KV_DIM + kh * HEAD_DIM
            tl.store(K_OUT + base_k + d_half[None, :], y0, mask=rmask[:, None])
            tl.store(K_OUT + base_k + HALF_DIM + d_half[None, :], y1, mask=rmask[:, None])

    @triton.jit
    def _qk_rmsnorm_rope_bwd_kernel(
        DQ, DK, QKV, QW, KW, COS, SIN, RSTD_QK, DQKV, DW_PART, T, n_progs_t,
        N_Q: tl.constexpr,
        TOTAL_H: tl.constexpr,
        Q_DIM: tl.constexpr,
        KV_DIM: tl.constexpr,
        QKV_DIM: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        h = tl.program_id(1)
        d_half = tl.arange(0, HALF_DIM)
        col_off = h * HEAD_DIM

        if h < N_Q:
            w0 = tl.load(QW + d_half).to(tl.float32)
            w1 = tl.load(QW + HALF_DIM + d_half).to(tl.float32)
        else:
            w0 = tl.load(KW + d_half).to(tl.float32)
            w1 = tl.load(KW + HALF_DIM + d_half).to(tl.float32)

        dw0_acc = tl.zeros([HALF_DIM], dtype=tl.float32)
        dw1_acc = tl.zeros([HALF_DIM], dtype=tl.float32)

        row_base = pid_t * BLOCK_T
        while row_base < T:
            rows = row_base + tl.arange(0, BLOCK_T)
            rmask = rows < T
            rows_i64 = rows.to(tl.int64)
            base_trig = rows_i64[:, None] * HALF_DIM + d_half[None, :]
            c = tl.load(COS + base_trig, mask=rmask[:, None], other=0.0).to(tl.float32)
            s = tl.load(SIN + base_trig, mask=rmask[:, None], other=0.0).to(tl.float32)

            if h < N_Q:
                base_q = rows_i64[:, None] * Q_DIM + h * HEAD_DIM
                dy0 = tl.load(DQ + base_q + d_half[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
                dy1 = tl.load(DQ + base_q + HALF_DIM + d_half[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            else:
                kh = h - N_Q
                base_k = rows_i64[:, None] * KV_DIM + kh * HEAD_DIM
                dy0 = tl.load(DK + base_k + d_half[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
                dy1 = tl.load(DK + base_k + HALF_DIM + d_half[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)

            dn0 = dy0 * c + dy1 * s
            dn1 = dy1 * c - dy0 * s

            base_in = rows_i64[:, None] * QKV_DIM + col_off
            x0 = tl.load(QKV + base_in + d_half[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            x1 = tl.load(QKV + base_in + HALF_DIM + d_half[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_QK + rows_i64 * TOTAL_H + h, mask=rmask, other=0.0).to(tl.float32)

            xh0 = x0 * rstd[:, None]
            xh1 = x1 * rstd[:, None]
            dw0_acc += tl.sum(dn0 * xh0.to(tl.bfloat16).to(tl.float32), axis=0)
            dw1_acc += tl.sum(dn1 * xh1.to(tl.bfloat16).to(tl.float32), axis=0)

            wdy0 = dn0 * w0[None, :]
            wdy1 = dn1 * w1[None, :]
            c1 = (tl.sum(wdy0 * xh0, axis=1) + tl.sum(wdy1 * xh1, axis=1)) * (1.0 / HEAD_DIM)
            dx0 = ((wdy0 - xh0 * c1[:, None]) * rstd[:, None]).to(tl.bfloat16)
            dx1 = ((wdy1 - xh1 * c1[:, None]) * rstd[:, None]).to(tl.bfloat16)

            tl.store(DQKV + base_in + d_half[None, :], dx0, mask=rmask[:, None])
            tl.store(DQKV + base_in + HALF_DIM + d_half[None, :], dx1, mask=rmask[:, None])
            row_base += n_progs_t * BLOCK_T

        dw_base = (pid_t.to(tl.int64) * TOTAL_H + h) * HEAD_DIM
        tl.store(DW_PART + dw_base + d_half, dw0_acc)
        tl.store(DW_PART + dw_base + HALF_DIM + d_half, dw1_acc)

    @torch.library.custom_op("vimeml_arch2::qk_rmsnorm_rope", mutates_args=())
    def qk_rmsnorm_rope_op(
        qkv: torch.Tensor,
        qw: torch.Tensor,
        kw: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        n_heads: int,
        n_kv_heads: int,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv_c = qkv.contiguous()
        qw_c = qw.contiguous()
        kw_c = kw.contiguous()
        cos_c = cos_half.contiguous()
        sin_c = sin_half.contiguous()
        T = qkv_c.shape[0]
        head_dim = qw_c.shape[0]
        half_dim = head_dim // 2
        if head_dim % 2 != 0 or (half_dim & (half_dim - 1)) != 0:
            raise ValueError(f"Expected even power-of-two half head_dim, got head_dim={head_dim}")
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        qkv_dim = q_dim + 2 * kv_dim
        total_h = n_heads + n_kv_heads
        if qkv_c.shape[1] != qkv_dim:
            raise ValueError(f"Expected QKV dim={qkv_dim}, got {qkv_c.shape[1]}")
        q_out = torch.empty((T, n_heads, head_dim), dtype=torch.bfloat16, device=qkv_c.device)
        k_out = torch.empty((T, n_kv_heads, head_dim), dtype=torch.bfloat16, device=qkv_c.device)
        v_out = qkv_c[:, q_dim + kv_dim:].view(T, n_kv_heads, head_dim).contiguous()
        rstd_qk = torch.empty((T, total_h), dtype=torch.float32, device=qkv_c.device)
        if T > 0:
            grid = (triton.cdiv(T, 16), total_h)
            _qk_rmsnorm_rope_fwd_kernel[grid](
                qkv_c, qw_c, kw_c, cos_c, sin_c, q_out, k_out, rstd_qk, T, float(eps),
                N_Q=n_heads, TOTAL_H=total_h, Q_DIM=q_dim, KV_DIM=kv_dim,
                QKV_DIM=qkv_dim, HEAD_DIM=head_dim, HALF_DIM=half_dim,
                BLOCK_T=16, num_warps=4,
            )
        return q_out, k_out, v_out, rstd_qk

    @qk_rmsnorm_rope_op.register_fake
    def _(qkv, qw, kw, cos_half, sin_half, n_heads, n_kv_heads, eps=1e-5):
        T = qkv.shape[0]
        head_dim = qw.shape[0]
        total_h = n_heads + n_kv_heads
        return (
            torch.empty((T, n_heads, head_dim), dtype=torch.bfloat16, device=qkv.device),
            torch.empty((T, n_kv_heads, head_dim), dtype=torch.bfloat16, device=qkv.device),
            torch.empty((T, n_kv_heads, head_dim), dtype=torch.bfloat16, device=qkv.device),
            torch.empty((T, total_h), dtype=torch.float32, device=qkv.device),
        )

    @torch.library.custom_op("vimeml_arch2::qk_rmsnorm_rope_bwd", mutates_args=())
    def qk_rmsnorm_rope_bwd_op(
        dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
        qkv: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
        cos_half: torch.Tensor, sin_half: torch.Tensor, rstd_qk: torch.Tensor,
        n_heads: int, n_kv_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        qkv_c = qkv.contiguous()
        qw_c = qw.contiguous()
        kw_c = kw.contiguous()
        cos_c = cos_half.contiguous()
        sin_c = sin_half.contiguous()
        rstd_c = rstd_qk.contiguous()
        T = qkv_c.shape[0]
        head_dim = qw_c.shape[0]
        half_dim = head_dim // 2
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        qkv_dim = q_dim + 2 * kv_dim
        total_h = n_heads + n_kv_heads
        dqkv = torch.empty_like(qkv_c)
        if T == 0:
            return (
                dqkv,
                torch.zeros_like(qw_c, dtype=torch.float32),
                torch.zeros_like(kw_c, dtype=torch.float32),
            )
        dqkv[:, q_dim + kv_dim:] = dv.contiguous().view(T, kv_dim)
        n_progs_t = min(256, max(1, (T + 7) // 8))
        dw_part = torch.empty((n_progs_t, total_h, head_dim), dtype=torch.float32, device=qkv_c.device)
        _qk_rmsnorm_rope_bwd_kernel[(n_progs_t, total_h)](
            dq_c, dk_c, qkv_c, qw_c, kw_c, cos_c, sin_c, rstd_c, dqkv, dw_part, T, n_progs_t,
            N_Q=n_heads, TOTAL_H=total_h, Q_DIM=q_dim, KV_DIM=kv_dim,
            QKV_DIM=qkv_dim, HEAD_DIM=head_dim, HALF_DIM=half_dim,
            BLOCK_T=8, num_warps=4,
        )
        dqw = dw_part[:, :n_heads, :].sum(dim=(0, 1))
        dkw = dw_part[:, n_heads:, :].sum(dim=(0, 1))
        return dqkv, dqw, dkw

    @qk_rmsnorm_rope_bwd_op.register_fake
    def _(dq, dk, dv, qkv, qw, kw, cos_half, sin_half, rstd_qk, n_heads, n_kv_heads):
        return (
            torch.empty_like(qkv),
            torch.empty(qw.shape, dtype=torch.float32, device=qw.device),
            torch.empty(kw.shape, dtype=torch.float32, device=kw.device),
        )

    def _qk_rope_setup(ctx, inputs, output):
        qkv, qw, kw, cos_half, sin_half, n_heads, n_kv_heads, _ = inputs
        _, _, _, rstd_qk = output
        ctx.save_for_backward(qkv, qw, kw, cos_half, sin_half, rstd_qk)
        ctx.n_heads = n_heads
        ctx.n_kv_heads = n_kv_heads

    def _qk_rope_bwd(ctx, dq, dk, dv, drstd):
        qkv, qw, kw, cos_half, sin_half, rstd_qk = ctx.saved_tensors
        dqkv, dqw, dkw = qk_rmsnorm_rope_bwd_op(
            dq, dk, dv, qkv, qw, kw, cos_half, sin_half, rstd_qk,
            ctx.n_heads, ctx.n_kv_heads,
        )
        return dqkv, dqw, dkw, None, None, None, None, None

    qk_rmsnorm_rope_op.register_autograd(_qk_rope_bwd, setup_context=_qk_rope_setup)


def syncfree_weighted_ce(lm_head: nn.Module, hidden: torch.Tensor, labels: torch.Tensor, token_weights: torch.Tensor):
    """Cross-entropy over flat 1-D packed states without mask nonzero syncs."""
    logits = lm_head(hidden.reshape(-1, hidden.shape[-1]))
    per_tok = F.cross_entropy(logits, labels.reshape(-1), ignore_index=-100, reduction="none")
    loss_sum = (per_tok.float() * token_weights.reshape(-1)).sum()
    return loss_sum, per_tok.detach()


# ---------------------------------------------------------------------------
# Fused Arch2 Decoder (Standard State-Dict & Eager Inference Compatible)
# ---------------------------------------------------------------------------

def _make_rope_tables(max_pos: int, dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    pos = torch.arange(max_pos, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    return ang.cos(), ang.sin()


class FusedGQAttention(nn.Module):
    def __init__(self, config: A.Arch2Config):
        super().__init__()
        self.heads = config.n_heads
        self.kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.theta = config.rope_theta
        self.q_dim = self.heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.qkv_proj = nn.Linear(config.d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.projection = nn.Linear(self.q_dim, config.d_model, bias=False)
        self.query_norm = A.RMSNorm(self.head_dim, config.norm_eps)
        self.key_norm = A.RMSNorm(self.head_dim, config.norm_eps)

    def qkv(self, hidden, positions):
        """Contiguous row-slice projection matches Arch2Decoder.GQAttention.qkv bit-for-bit."""
        batch, time = hidden.shape[:2]
        w = self.qkv_proj.weight
        wq = w[:self.q_dim]
        wk = w[self.q_dim:self.q_dim + self.kv_dim]
        wv = w[self.q_dim + self.kv_dim:]
        query = self.query_norm(F.linear(hidden, wq).view(batch, time, self.heads, self.head_dim)).transpose(1, 2)
        key = self.key_norm(F.linear(hidden, wk).view(batch, time, self.kv_heads, self.head_dim)).transpose(1, 2)
        value = F.linear(hidden, wv).view(batch, time, self.kv_heads, self.head_dim).transpose(1, 2)
        return (A.rope(query, positions, self.theta).to(value.dtype),
                A.rope(key, positions, self.theta).to(value.dtype), value)

    def forward(self, hidden, positions, mask=None):
        batch, time = hidden.shape[:2]
        query, key, value = self.qkv(hidden, positions)
        if mask is None:
            out = A.sdpa_gqa(query, key, value, is_causal=True)
        elif isinstance(mask, torch.Tensor):
            out = A.sdpa_gqa(query, key, value, attn_mask=mask)
        else:
            from torch.nn.attention.flex_attention import flex_attention
            out = flex_attention(query, key, value, block_mask=mask, enable_gqa=True)
        return self.projection(out.transpose(1, 2).reshape(batch, time, self.q_dim))


class FusedSwiGLU(nn.Module):
    def __init__(self, config: A.Arch2Config):
        super().__init__()
        self.d_ff = config.d_ff
        self.gate_up_proj = nn.Linear(config.d_model, 2 * config.d_ff, bias=False)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, hidden):
        w = self.gate_up_proj.weight
        wg = w[:self.d_ff]
        wu = w[self.d_ff:]
        return self.down(F.silu(F.linear(hidden, wg)) * F.linear(hidden, wu))


class FusedArch2Block(nn.Module):
    def __init__(self, config: A.Arch2Config):
        super().__init__()
        self.attention_norm = A.RMSNorm(config.d_model, config.norm_eps)
        self.attention = FusedGQAttention(config)
        self.ffn_norm = A.RMSNorm(config.d_model, config.norm_eps)
        self.ffn = FusedSwiGLU(config)

    def forward(self, hidden, positions, mask=None):
        hidden = hidden + self.attention(self.attention_norm(hidden), positions, mask)
        return hidden + self.ffn(self.ffn_norm(hidden))


class FusedArch2Decoder(nn.Module):
    """Fused-projection Arch2 decoder preserving exact checkpoint and eager-eval equivalence."""

    packed_training = True

    def __init__(self, config: A.Arch2Config = A.GPTZh800mArch2Config()):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(FusedArch2Block(config) for _ in range(config.n_layers))
        self.final_norm = A.RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(A.Arch2Decoder._initialize)
        self.lm_head.weight = self.token_embedding.weight
        for block in self.blocks:
            for projection in (block.attention.projection, block.ffn.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.n_layers))
        max_rope_pos = max(config.pack_length * 2, 4096)
        cos_half, sin_half = _make_rope_tables(max_rope_pos, config.head_dim, config.rope_theta)
        self.register_buffer("cos_half_table", cos_half, persistent=False)
        self.register_buffer("sin_half_table", sin_half, persistent=False)

    @classmethod
    def from_arch2(cls, reference: A.Arch2Decoder) -> "FusedArch2Decoder":
        rng = torch.get_rng_state()
        try:
            model = cls(reference.config)
        finally:
            torch.set_rng_state(rng)
        model.load_from_unfused_state_dict(reference.state_dict())
        return model

    def load_from_unfused_state_dict(self, sd: dict[str, torch.Tensor]):
        remapped = {}
        skip_suffixes = (
            "attention.query.weight",
            "attention.key.weight",
            "attention.value.weight",
            "ffn.gate.weight",
            "ffn.up.weight",
        )
        for k, v in sd.items():
            if k.startswith("blocks.") and ".".join(k.split(".")[2:]) in skip_suffixes:
                continue
            remapped[k] = v
        for bi in range(len(self.blocks)):
            remapped[f"blocks.{bi}.attention.qkv_proj.weight"] = torch.cat([
                sd[f"blocks.{bi}.attention.query.weight"],
                sd[f"blocks.{bi}.attention.key.weight"],
                sd[f"blocks.{bi}.attention.value.weight"],
            ], dim=0)
            remapped[f"blocks.{bi}.ffn.gate_up_proj.weight"] = torch.cat([
                sd[f"blocks.{bi}.ffn.gate.weight"],
                sd[f"blocks.{bi}.ffn.up.weight"],
            ], dim=0)
        self.load_state_dict(remapped, strict=True)

    def to_unfused_state_dict(self, cpu: bool = False) -> dict[str, torch.Tensor]:
        def export_tensor(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to("cpu", copy=True) if cpu else t.detach().clone()

        sd = super().state_dict()
        out = {}
        q_dim = self.config.n_heads * self.config.head_dim
        kv_dim = self.config.n_kv_heads * self.config.head_dim
        d_ff = self.config.d_ff
        for k, v in sd.items():
            if k.endswith(".attention.qkv_proj.weight"):
                prefix = k[: -len("qkv_proj.weight")]
                q, kw, vw = v.split([q_dim, kv_dim, kv_dim], dim=0)
                out[prefix + "query.weight"] = export_tensor(q)
                out[prefix + "key.weight"] = export_tensor(kw)
                out[prefix + "value.weight"] = export_tensor(vw)
            elif k.endswith(".ffn.gate_up_proj.weight"):
                prefix = k[: -len("gate_up_proj.weight")]
                g, u = v.split([d_ff, d_ff], dim=0)
                out[prefix + "gate.weight"] = export_tensor(g)
                out[prefix + "up.weight"] = export_tensor(u)
            else:
                out[k] = export_tensor(v)
        return out

    # ---- Eager 2-D forward & inference paths (mirrors Arch2Decoder) -------

    def attention_mask(self, segments):
        return A.Arch2Decoder.attention_mask(self, segments)

    def positions_and_mask(self, input_ids, segments=None):
        return A.Arch2Decoder.positions_and_mask(self, input_ids, segments)

    def hidden_states(self, input_ids, positions, mask):
        return A.Arch2Decoder.hidden_states(self, input_ids, positions, mask)

    def forward(self, input_ids, labels=None, token_weights=None, segments=None):
        return A.Arch2Decoder.forward(self, input_ids, labels, token_weights, segments)

    def embed(self, tokens, positions=None):
        return self.token_embedding(tokens)

    def layer_qkv(self, block, hidden, positions):
        return block.attention.qkv(block.attention_norm(hidden), positions)

    def new_cache(self, batch_size=1):
        return A.Arch2Decoder.new_cache(self, batch_size)

    @torch.inference_mode()
    def forward_cached(self, input_ids, cache):
        return A.Arch2Decoder.forward_cached(self, input_ids, cache)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def configuration(self):
        return asdict(self.config)

    # ---- Packed 1-D BF16 training path ------------------------------------

    def hidden_states_1d(self, input_ids: torch.Tensor, positions: torch.Tensor, attn_1d_fn) -> torch.Tensor:
        if triton is None:
            raise RuntimeError("Triton is required for 1-D varlen training")
        T = input_ids.shape[0]
        if T % VARLEN_BLOCK_SIZE != 0:
            raise ValueError(f"Expected packed 1-D length divisible by {VARLEN_BLOCK_SIZE}, got {T}")
        B64 = T // VARLEN_BLOCK_SIZE
        # Keep a [B64, 64, d_model] 3-D view and cast projections before adding into the
        # FP32 residual stream so compiled linear epilogues stay dtype-consistent.
        hidden_3d = self.token_embedding(input_ids.view(B64, VARLEN_BLOCK_SIZE)).float()
        cos_h = self.cos_half_table[positions]
        sin_h = self.sin_half_table[positions]
        c = self.config
        for b in self.blocks:
            a = b.attention
            h_att, _ = rmsnorm_bf16_op(hidden_3d, b.attention_norm.weight, b.attention_norm.eps)
            qkv = a.qkv_proj(h_att).reshape(T, a.q_dim + 2 * a.kv_dim).to(torch.bfloat16)
            q, k, v, _ = qk_rmsnorm_rope_op(
                qkv, a.query_norm.weight, a.key_norm.weight,
                cos_h, sin_h, c.n_heads, c.n_kv_heads, a.query_norm.eps,
            )
            out = attn_1d_fn(q, k, v).reshape(B64, VARLEN_BLOCK_SIZE, a.q_dim)
            hidden_3d = hidden_3d + a.projection(out).to(hidden_3d.dtype)
            h_ffn, _ = rmsnorm_bf16_op(hidden_3d, b.ffn_norm.weight, b.ffn_norm.eps)
            gu = b.ffn.gate_up_proj(h_ffn)
            act = swiglu_gate_up_op(gu)
            hidden_3d = hidden_3d + b.ffn.down(act).to(hidden_3d.dtype)
        h_final, _ = rmsnorm_bf16_op(hidden_3d, self.final_norm.weight, self.final_norm.eps)
        return h_final.reshape(T, c.d_model)


# ---------------------------------------------------------------------------
# Bidirectional AdamW Optimizer State-Dict Converters
# ---------------------------------------------------------------------------

def _export_opt_entry(entry: dict, cpu: bool, row_slice=None) -> dict:
    out = {}
    for k, v in entry.items():
        if torch.is_tensor(v):
            src = v[row_slice] if (row_slice is not None and k in ("exp_avg", "exp_avg_sq")) else v
            out[k] = src.detach().to("cpu", copy=True) if cpu else src.detach().clone()
        else:
            out[k] = v
    return out


def _cat_opt_entries(entries: list[dict]) -> dict:
    out = {}
    keys = entries[0].keys()
    for k in keys:
        if k in ("exp_avg", "exp_avg_sq"):
            out[k] = torch.cat([e[k].detach() for e in entries], dim=0).clone()
        elif torch.is_tensor(entries[0][k]):
            out[k] = entries[0][k].detach().clone()
        else:
            out[k] = entries[0][k]
    return out


def unfuse_optimizer_state_dict(opt_sd: dict, config: A.Arch2Config, cpu: bool = False) -> dict:
    """Convert AdamW state from FusedArch2Decoder layout to standard Arch2Decoder layout."""
    n_layers = config.n_layers
    fused_decay = 1 + 4 * n_layers
    unfused_decay = 1 + 7 * n_layers
    no_decay = 4 * n_layers + 1
    groups = opt_sd.get("param_groups", [])
    if len(groups) != 2 or len(groups[0]["params"]) != fused_decay or len(groups[1]["params"]) != no_decay:
        raise ValueError("Unexpected optimizer param_groups layout for FusedArch2Decoder")
    new_groups = [
        {**groups[0], "params": list(range(unfused_decay))},
        {**groups[1], "params": list(range(unfused_decay, unfused_decay + no_decay))},
    ]
    state = opt_sd.get("state", {})
    if not state:
        return {"state": {}, "param_groups": new_groups}

    q_dim = config.n_heads * config.head_dim
    kv_dim = config.n_kv_heads * config.head_dim
    d_ff = config.d_ff
    new_state = {}
    if 0 in state:
        new_state[0] = _export_opt_entry(state[0], cpu)

    for layer in range(n_layers):
        f_base = 1 + 4 * layer
        u_base = 1 + 7 * layer
        if f_base in state:
            e = state[f_base]
            new_state[u_base + 0] = _export_opt_entry(e, cpu, slice(0, q_dim))
            new_state[u_base + 1] = _export_opt_entry(e, cpu, slice(q_dim, q_dim + kv_dim))
            new_state[u_base + 2] = _export_opt_entry(e, cpu, slice(q_dim + kv_dim, q_dim + 2 * kv_dim))
        if (f_base + 1) in state:
            new_state[u_base + 3] = _export_opt_entry(state[f_base + 1], cpu)
        if (f_base + 2) in state:
            e = state[f_base + 2]
            new_state[u_base + 4] = _export_opt_entry(e, cpu, slice(0, d_ff))
            new_state[u_base + 5] = _export_opt_entry(e, cpu, slice(d_ff, 2 * d_ff))
        if (f_base + 3) in state:
            new_state[u_base + 6] = _export_opt_entry(state[f_base + 3], cpu)

    shift = unfused_decay - fused_decay
    for pid in range(fused_decay, fused_decay + no_decay):
        if pid in state:
            new_state[pid + shift] = _export_opt_entry(state[pid], cpu)

    return {"state": new_state, "param_groups": new_groups}


def fuse_optimizer_state_dict(opt_sd: dict, config: A.Arch2Config) -> dict:
    """Convert AdamW state from standard Arch2Decoder layout to FusedArch2Decoder layout."""
    n_layers = config.n_layers
    fused_decay = 1 + 4 * n_layers
    unfused_decay = 1 + 7 * n_layers
    no_decay = 4 * n_layers + 1
    groups = opt_sd.get("param_groups", [])
    if len(groups) != 2 or len(groups[0]["params"]) != unfused_decay or len(groups[1]["params"]) != no_decay:
        raise ValueError("Unexpected optimizer param_groups layout for Arch2Decoder")
    new_groups = [
        {**groups[0], "params": list(range(fused_decay))},
        {**groups[1], "params": list(range(fused_decay, fused_decay + no_decay))},
    ]
    state = opt_sd.get("state", {})
    if not state:
        return {"state": {}, "param_groups": new_groups}

    new_state = {}
    if 0 in state:
        new_state[0] = _export_opt_entry(state[0], cpu=False)

    for layer in range(n_layers):
        f_base = 1 + 4 * layer
        u_base = 1 + 7 * layer
        if all((u_base + j) in state for j in (0, 1, 2)):
            new_state[f_base] = _cat_opt_entries([state[u_base], state[u_base + 1], state[u_base + 2]])
        if (u_base + 3) in state:
            new_state[f_base + 1] = _export_opt_entry(state[u_base + 3], cpu=False)
        if (u_base + 4) in state and (u_base + 5) in state:
            new_state[f_base + 2] = _cat_opt_entries([state[u_base + 4], state[u_base + 5]])
        if (u_base + 6) in state:
            new_state[f_base + 3] = _export_opt_entry(state[u_base + 6], cpu=False)

    shift = unfused_decay - fused_decay
    for pid in range(unfused_decay, unfused_decay + no_decay):
        if pid in state:
            new_state[pid - shift] = _export_opt_entry(state[pid], cpu=False)

    return {"state": new_state, "param_groups": new_groups}


# ---------------------------------------------------------------------------
# 1-D Data Pipeline & Balanced Multi-Pass Collator
# ---------------------------------------------------------------------------

def enable_fast_arrays(dataset) -> None:
    """Recursively enable zero-copy uint16 reads on SentenceWindowDataset instances."""
    if isinstance(dataset, SentenceWindowDataset):
        dataset.fast_arrays = True
        return
    if isinstance(dataset, MixtureWindowDataset):
        enable_fast_arrays(dataset.base)
    elif isinstance(dataset, JoinedPrefixWindows):
        for base in dataset.bases:
            enable_fast_arrays(base)


class RankShardedPrefetchBatchSampler:
    """Prefetch and stride-partition global batches for one rank on a background thread."""

    def __init__(self, base_sampler, rank: int, world: int):
        self.base = base_sampler
        self.rank = rank
        self.world = world

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        self.base.set_epoch(epoch, start_batch)

    def __len__(self) -> int:
        return len(self.base)

    def __iter__(self):
        q = queue.Queue(maxsize=32)
        stop = object()

        def producer():
            try:
                for batch in self.base:
                    q.put(batch[self.rank :: self.world])
            except BaseException as err:
                q.put(err)
            finally:
                q.put(stop)

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        while True:
            item = q.get()
            if item is stop:
                break
            if isinstance(item, BaseException):
                raise item
            yield item


class Worker1DLMCollator:
    """Pack per-sample arrays directly into flat 1-D tensors inside DataLoader workers."""

    def __call__(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        if not samples:
            z = torch.zeros(0, dtype=torch.int64)
            return {
                "ids": z,
                "lbl": z.clone(),
                "pos": z.clone(),
                "lens": torch.zeros(0, dtype=torch.int32),
                "meta": torch.zeros(3, dtype=torch.int64),
            }
        lens = np.fromiter((len(s["input_ids"]) for s in samples), dtype=np.int32, count=len(samples))
        total_t = int(lens.sum())
        ids = np.empty(total_t, dtype=np.int64)
        lbl = np.empty(total_t, dtype=np.int64)
        pos = np.empty(total_t, dtype=np.int64)
        off = 0
        for sample, length in zip(samples, lens):
            n = int(length)
            ids[off : off + n] = sample["input_ids"]
            lbl[off : off + n] = sample["labels"]
            pos[off : off + n] = np.arange(n, dtype=np.int64)
            off += n
        sup_tok = int((lbl != -100).sum())
        return {
            "ids": torch.from_numpy(ids),
            "lbl": torch.from_numpy(lbl),
            "pos": torch.from_numpy(pos),
            "lens": torch.from_numpy(lens),
            "meta": torch.tensor([sup_tok, total_t, len(samples)], dtype=torch.int64),
        }


class Sharded1DPinyinDataset:
    """Rank-sharded 1-D pinyin step dataset preserving exact global crop RNG progression."""

    def __init__(self, sched, rank: int, world: int, kinds: tuple[str, ...]):
        self.sched = sched
        self.rank = rank
        self.world = world
        self.kinds = list(kinds)

    def __len__(self) -> int:
        return len(self.sched)

    def __getitem__(self, step: int) -> dict[str, torch.Tensor]:
        from vimeml.training import joint_zh_pinyin as JP

        rng = np.random.default_rng([self.sched.seed, 1 << 20, step])
        all_ids, all_lbl, all_pos, all_kind, all_lens = [], [], [], [], []
        tok_counts = [0] * len(self.kinds)
        example_counts = [0] * len(self.kinds)
        for source, kind, store, _ in self.sched.sources:
            k_idx = 1 + self.kinds.index(kind)
            indices = self.sched.indices(kind, step, source)
            for pos_in_batch, index in enumerate(indices):
                first = int(store.first[index])
                mine = (pos_in_batch % self.world) == self.rank
                if first != 1 and not mine:
                    continue
                st, ed = int(store.offsets[index]), int(store.offsets[index + 1])
                ids_u2 = store.ids[st:ed]
                crop = 0
                if (
                    first == 1
                    and int(ids_u2[0]) == 2
                    and (len(ids_u2) - 1 - JP.CROP_MINIMUM) >= 1
                    and rng.random() < self.sched.crop_probability
                ):
                    crop = 1 + int(rng.integers(len(ids_u2) - 1 - JP.CROP_MINIMUM))
                if not mine:
                    continue
                if first == 1:
                    sub = ids_u2[crop:]
                    arr_id = sub[:-1].astype(np.int64)
                    arr_lb = sub[1:].astype(np.int64)
                    sup = len(arr_lb)
                else:
                    arr_id = ids_u2[:-1].astype(np.int64)
                    arr_lb = np.empty(len(arr_id), dtype=np.int64)
                    arr_lb[: first - 1] = -100
                    arr_lb[first - 1 :] = ids_u2[first:]
                    sup = len(ids_u2) - first
                n = len(arr_id)
                all_ids.append(arr_id)
                all_lbl.append(arr_lb)
                all_pos.append(np.arange(n, dtype=np.int64))
                all_kind.append(np.full(n, k_idx, dtype=np.int64))
                all_lens.append(n)
                tok_counts[k_idx - 1] += sup
                example_counts[k_idx - 1] += 1
        if not all_ids:
            z = torch.zeros(0, dtype=torch.int64)
            return {
                "ids": z,
                "lbl": z.clone(),
                "pos": z.clone(),
                "kind": z.clone(),
                "lens": torch.zeros(0, dtype=torch.int32),
                "toks": torch.tensor(tok_counts, dtype=torch.int64),
                "examples": torch.tensor(example_counts, dtype=torch.int64),
            }
        return {
            "ids": torch.from_numpy(np.concatenate(all_ids)),
            "lbl": torch.from_numpy(np.concatenate(all_lbl)),
            "pos": torch.from_numpy(np.concatenate(all_pos)),
            "kind": torch.from_numpy(np.concatenate(all_kind)),
            "lens": torch.tensor(all_lens, dtype=torch.int32),
            "toks": torch.tensor(tok_counts, dtype=torch.int64),
            "examples": torch.tensor(example_counts, dtype=torch.int64),
        }


def split_and_pad_1d_passes(
    lm: dict[str, torch.Tensor],
    py: dict[str, torch.Tensor] | None,
    n_kinds: int,
    max_pass_tokens: int,
    active_buckets: list[int],
    block_size: int = VARLEN_BLOCK_SIZE,
) -> list[dict]:
    """Concatenate 1-D LM and optional pinyin segments, split into balanced passes, and bucket-pad."""
    lm_ids, lm_lbl, lm_pos, lm_lens = lm["ids"], lm["lbl"], lm["pos"], lm["lens"]
    t_lm = int(lm_ids.shape[0])
    if py is not None and int(py["ids"].shape[0]) > 0:
        py_ids, py_lbl, py_pos, py_kind, py_lens = py["ids"], py["lbl"], py["pos"], py["kind"], py["lens"]
        all_ids = torch.cat([lm_ids, py_ids])
        all_lbl = torch.cat([lm_lbl, py_lbl])
        all_pos = torch.cat([lm_pos, py_pos])
        all_kind = torch.cat([torch.zeros(t_lm, dtype=torch.int64), py_kind])
        all_lens = torch.cat([lm_lens, py_lens])
    else:
        all_ids = lm_ids
        all_lbl = lm_lbl
        all_pos = lm_pos
        all_kind = torch.zeros(t_lm, dtype=torch.int64)
        all_lens = lm_lens

    total = int(all_ids.shape[0])
    if total == 0:
        return []
    if all_lens.numel() > 0 and int(all_lens.max().item()) > max_pass_tokens:
        raise ValueError(f"Single segment length {int(all_lens.max().item())} exceeds max_pass_tokens={max_pass_tokens}")

    if total <= max_pass_tokens:
        slices = [(0, total, all_lens)]
    else:
        rem_passes = (total + max_pass_tokens - 1) // max_pass_tokens
        cum = torch.cumsum(all_lens, 0, dtype=torch.int64)
        slices = []
        seg_start = 0
        tok_start = 0
        n_segs = int(all_lens.shape[0])
        while seg_start < n_segs:
            rem_tok = total - tok_start
            step_budget = min(max_pass_tokens, (rem_tok + rem_passes - 1) // rem_passes)
            target_tok = tok_start + step_budget
            end_seg = int(torch.searchsorted(cum, target_tok, right=True).item())
            if end_seg <= seg_start:
                end_seg = seg_start + 1
            while end_seg > seg_start + 1 and int(cum[end_seg - 1].item()) - tok_start > max_pass_tokens:
                end_seg -= 1
            tok_end = int(cum[end_seg - 1].item())
            slices.append((tok_start, tok_end, all_lens[seg_start:end_seg]))
            seg_start = end_seg
            tok_start = tok_end
            if rem_passes > 1:
                rem_passes -= 1

    passes = []
    for tok_a, tok_b, seg_lens in slices:
        valid_t = tok_b - tok_a
        bucket_t = ceil_bucket(valid_t, active_buckets)
        pad = bucket_t - valid_t
        if pad:
            ids_p = torch.cat([all_ids[tok_a:tok_b], torch.zeros(pad, dtype=torch.int64)])
            lbl_p = torch.cat([all_lbl[tok_a:tok_b], torch.full((pad,), -100, dtype=torch.int64)])
            pos_p = torch.cat([all_pos[tok_a:tok_b], torch.zeros(pad, dtype=torch.int64)])
            kind_p = torch.cat([all_kind[tok_a:tok_b], torch.zeros(pad, dtype=torch.int64)])
        else:
            ids_p = all_ids[tok_a:tok_b]
            lbl_p = all_lbl[tok_a:tok_b]
            pos_p = all_pos[tok_a:tok_b]
            kind_p = all_kind[tok_a:tok_b]

        loss_kind = torch.where(lbl_p != -100, kind_p, n_kinds)
        cu_valid = torch.cat([torch.zeros(1, dtype=torch.int32), torch.cumsum(seg_lens, 0, dtype=torch.int32)])
        tile_seg, tile_off = build_varlen_tiles_from_lens_cpu(seg_lens, block_size=block_size)
        passes.append({
            "T_b": bucket_t,
            "valid_T": valid_t,
            "ids": ids_p,
            "lbl": lbl_p,
            "pos": pos_p,
            "kind": kind_p,
            "loss_kind": loss_kind,
            "cu_valid": cu_valid,
            "tile_seg": tile_seg,
            "tile_off": tile_off,
        })
    return passes


# ---------------------------------------------------------------------------
# Compiled Module, Warmup, and Joint Update Step
# ---------------------------------------------------------------------------

class VarlenTrainingModule(nn.Module):
    """Compiled 1-D varlen forward wrapper around a FusedArch2Decoder."""

    def __init__(
        self,
        core: FusedArch2Decoder,
        block_size: int = VARLEN_BLOCK_SIZE,
        compile_graph: bool = True,
        compile_mode: str = "default",
    ):
        super().__init__()
        self.core = core
        self.block_size = block_size
        self.compile_mode = compile_mode
        self._compiled_fn = (
            torch.compile(self._impl_1d, dynamic=False, mode=compile_mode) if compile_graph else self._impl_1d
        )

    def _impl_1d(self, ids, pos, lbl, weights, cu, tile_seg, tile_off):
        def attn(q, k, v):
            return triton_varlen_gqa_op(q, k, v, cu, tile_seg, tile_off, self.block_size)[0]

        hidden = self.core.hidden_states_1d(ids, pos, attn)
        return syncfree_weighted_ce(self.core.lm_head, hidden, lbl, weights)

    def forward(self, ids, pos, lbl, weights, cu, tile_seg, tile_off):
        return self._compiled_fn(ids, pos, lbl, weights, cu, tile_seg, tile_off)


def prewarm_varlen_buckets(
    wrapper: VarlenTrainingModule,
    optimizer: torch.optim.Optimizer,
    buckets: list[int],
    block_size: int,
    device: torch.device,
) -> dict:
    """Warm compiled graphs across all padded token buckets before timed steps."""
    if torch._dynamo.config.cache_size_limit < 128:
        torch._dynamo.config.cache_size_limit = 128
    t0 = time.perf_counter()
    seg_unit = 512
    for tb in buckets:
        d_ids = torch.zeros(tb, dtype=torch.long, device=device)
        d_pos = torch.zeros(tb, dtype=torch.long, device=device)
        d_lbl = torch.full((tb,), -100, dtype=torch.long, device=device)
        d_w = torch.zeros(tb, dtype=torch.float32, device=device)
        n_segs = max(1, tb // seg_unit)
        d_lens = torch.full((n_segs,), seg_unit, dtype=torch.int32)
        d_cu = torch.arange(0, tb + 1, seg_unit, dtype=torch.int32, device=device)
        ts_c, to_c = build_varlen_tiles_from_lens_cpu(d_lens, block_size=block_size)
        d_ts = ts_c.to(device)
        d_to = to_c.to(device)
        torch._dynamo.mark_dynamic(d_cu, 0)
        torch._dynamo.mark_dynamic(d_ts, 0)
        torch._dynamo.mark_dynamic(d_to, 0)
        with torch.autocast("cuda", torch.bfloat16):
            ls, _ = wrapper(d_ids, d_pos, d_lbl, d_w, d_cu, d_ts, d_to)
        ls.backward()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return {
        "implementation": "1-D varlen compiled fused backbone + Triton GQA",
        "compile_mode": wrapper.compile_mode,
        "buckets": len(buckets),
        "max_pass_tokens": buckets[-1],
        "warmup_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint_inference": "Standard Arch2Decoder compatible",
    }


def update_joint_varlen(
    model: FusedArch2Decoder,
    varlen_net: nn.Module,
    optimizer: torch.optim.Optimizer,
    lm_batch: dict[str, torch.Tensor],
    py_batch: dict[str, torch.Tensor] | None,
    pinyin_kinds: tuple[str, ...],
    weights: dict[str, float],
    settings: dict,
    device: torch.device,
    precision: str,
    ctx,
    max_pass_tokens: int,
    active_buckets: list[int],
    block_size: int = VARLEN_BLOCK_SIZE,
) -> dict:
    """Run one 1-D varlen joint LM+pinyin update across DDP ranks with two small collectives."""
    kinds = ["lm"] + list(pinyin_kinds)
    n_kinds = len(kinds)
    lm_meta = lm_batch["meta"]
    if py_batch is not None:
        local_counts = torch.cat([lm_meta[:1], py_batch["toks"], lm_meta[1:3], py_batch["examples"]])
    else:
        local_counts = torch.cat([lm_meta[:1], lm_meta[1:3]])
    counts_gpu = local_counts.to(device, non_blocking=True)
    if ctx.active:
        dist.all_reduce(counts_gpu)

    global_sup = counts_gpu[:n_kinds]
    if int(global_sup[0].item()) <= 0:
        raise ValueError("The LM task needs supervised targets")

    weights_gpu = torch.tensor([weights[k] * ctx.world for k in kinds], dtype=torch.float32, device=device)
    scale_gpu = weights_gpu / global_sup.clamp(min=1).to(torch.float32)

    pack_began = time.perf_counter()
    work = split_and_pad_1d_passes(
        lm_batch, py_batch, n_kinds,
        max_pass_tokens=max_pass_tokens,
        active_buckets=active_buckets,
        block_size=block_size,
    )
    if not work:
        dummy_len = active_buckets[0]
        work = [{
            "T_b": dummy_len,
            "valid_T": 0,
            "ids": torch.zeros(dummy_len, dtype=torch.int64),
            "lbl": torch.full((dummy_len,), -100, dtype=torch.int64),
            "pos": torch.zeros(dummy_len, dtype=torch.int64),
            "kind": torch.zeros(dummy_len, dtype=torch.int64),
            "loss_kind": torch.full((dummy_len,), n_kinds, dtype=torch.int64),
            "cu_valid": torch.zeros(1, dtype=torch.int32),
            "tile_seg": torch.zeros(0, dtype=torch.int32),
            "tile_off": torch.zeros(0, dtype=torch.int32),
        }]
    pack_seconds = time.perf_counter() - pack_began

    optimizer.zero_grad(set_to_none=True)
    totals_gpu = torch.zeros(n_kinds + 1, dtype=torch.float32, device=device)
    step_padded = 0
    for idx_p, p in enumerate(work):
        ids_g = p["ids"].to(device, non_blocking=True)
        pos_g = p["pos"].to(device, non_blocking=True)
        lbl_g = p["lbl"].to(device, non_blocking=True)
        lk_g = p["loss_kind"].to(device, non_blocking=True).reshape(-1)
        w_g = scale_gpu[p["kind"].to(device, non_blocking=True)]
        cu_g = p["cu_valid"].to(device, non_blocking=True)
        ts_g = p["tile_seg"].to(device, non_blocking=True)
        to_g = p["tile_off"].to(device, non_blocking=True)
        torch._dynamo.mark_dynamic(cu_g, 0)
        torch._dynamo.mark_dynamic(ts_g, 0)
        torch._dynamo.mark_dynamic(to_g, 0)

        with ctx.no_sync(varlen_net, idx_p == len(work) - 1):
            with amp_context(device, precision):
                ls, per_tok = varlen_net(ids_g, pos_g, lbl_g, w_g, cu_g, ts_g, to_g)
            ls.backward()

        totals_gpu.index_add_(0, lk_g, per_tok.float())
        step_padded += p["T_b"]

    grad_norm = float(torch.nn.utils.clip_grad_norm_(
        model.parameters(), settings["grad_clip"], error_if_nonfinite=True,
    ))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    reduce_vec = torch.zeros(n_kinds + 1, dtype=torch.float64, device=device)
    reduce_vec[:n_kinds] = totals_gpu[:n_kinds].double()
    reduce_vec[n_kinds] = float(step_padded)
    if ctx.active:
        dist.all_reduce(reduce_vec)

    reduced_list = reduce_vec.tolist()
    sums_list = reduced_list[:n_kinds]
    global_padded = int(reduced_list[n_kinds])
    if not all(math.isfinite(v) for v in sums_list):
        raise FloatingPointError("Non-finite joint training loss")

    counts_list = counts_gpu.tolist()
    lm_sup = int(counts_list[0])
    py_sups = [int(x) for x in counts_list[1:n_kinds]]
    lm_inputs = int(counts_list[n_kinds])
    lm_examples = int(counts_list[n_kinds + 1])
    py_examples = [int(x) for x in counts_list[n_kinds + 2 : n_kinds + 2 + len(pinyin_kinds)]]

    pinyin_report = {}
    for idx, kind in enumerate(pinyin_kinds):
        tok_k = py_sups[idx]
        if tok_k > 0:
            pinyin_report[kind] = {
                "loss": sums_list[1 + idx] / tok_k,
                "supervised_tokens": tok_k,
                "examples": py_examples[idx],
            }

    return {
        "loss": sums_list[0] / lm_sup,
        "supervised_tokens": lm_sup,
        "input_tokens": lm_inputs,
        "examples": lm_examples,
        "padded_positions": global_padded,
        "grad_norm": grad_norm,
        "pinyin": pinyin_report,
        "timing": {"pack": pack_seconds, "passes": len(work), "padded": step_padded},
    }
