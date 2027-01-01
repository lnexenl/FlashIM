# Portions adapted from RoMaV2 (MIT, Copyright (c) 2025 Johan Edstedt); see THIRD_PARTY_NOTICES.md.
"""Triton attention kernels: one-launch RoPE for Q/K (ported from RoMaV2 ``rope_fusion.py``) and multi-scale
deformable attention."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice

from flashim import ops
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature


@triton.jit
def _rope_qk_kernel(
    q_ptr,
    k_ptr,
    sin_ptr,
    cos_ptr,
    q_out_ptr,
    k_out_ptr,
    q_stride_b,
    q_stride_h,
    q_stride_n,
    q_stride_d,
    k_stride_b,
    k_stride_h,
    k_stride_n,
    k_stride_d,
    sin_stride_n,
    sin_stride_d,
    cos_stride_n,
    cos_stride_d,
    H,
    N,
    PREFIX,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TABLES_FP32: tl.constexpr,
    TABLES_BF16: tl.constexpr,
):
    """Apply half-split RoPE to Q and K in one launch using two contiguous half-loads per tensor
    (2.9-4.4x faster on sm_90 than the single-row double-load rotated_d gather)."""
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = (bh % H).to(tl.int64)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    hd = tl.arange(0, BLOCK_HD)
    ok = (n < N)[:, None] & (hd < HALF_D)[None, :]
    do_rope = (n >= PREFIX)[:, None]
    rope_n = tl.maximum(n - PREFIX, 0)

    s0 = tl.load(sin_ptr + rope_n[:, None] * sin_stride_n + hd[None, :] * sin_stride_d, mask=ok, other=0.0)
    c0 = tl.load(cos_ptr + rope_n[:, None] * cos_stride_n + hd[None, :] * cos_stride_d, mask=ok, other=0.0)
    s1 = tl.load(sin_ptr + rope_n[:, None] * sin_stride_n + (hd[None, :] + HALF_D) * sin_stride_d, mask=ok, other=0.0)
    c1 = tl.load(cos_ptr + rope_n[:, None] * cos_stride_n + (hd[None, :] + HALF_D) * cos_stride_d, mask=ok, other=0.0)

    q_base = q_ptr + b * q_stride_b + h * q_stride_h + n[:, None] * q_stride_n
    q0 = tl.load(q_base + hd[None, :] * q_stride_d, mask=ok, other=0.0)
    q1 = tl.load(q_base + (hd[None, :] + HALF_D) * q_stride_d, mask=ok, other=0.0)

    k_base = k_ptr + b * k_stride_b + h * k_stride_h + n[:, None] * k_stride_n
    k0 = tl.load(k_base + hd[None, :] * k_stride_d, mask=ok, other=0.0)
    k1 = tl.load(k_base + (hd[None, :] + HALF_D) * k_stride_d, mask=ok, other=0.0)

    if TABLES_FP32:
        qo0 = q0 * c0 + (-(q1 * s0))
        qo1 = q1 * c1 + (q0 * s1)
        ko0 = k0 * c0 + (-(k1 * s0))
        ko1 = k1 * c1 + (k0 * s1)
    elif TABLES_BF16:
        qo0 = ((q0 * c0).to(tl.bfloat16) + (-(q1 * s0)).to(tl.bfloat16)).to(tl.bfloat16)
        qo1 = ((q1 * c1).to(tl.bfloat16) + (q0 * s1).to(tl.bfloat16)).to(tl.bfloat16)
        ko0 = ((k0 * c0).to(tl.bfloat16) + (-(k1 * s0)).to(tl.bfloat16)).to(tl.bfloat16)
        ko1 = ((k1 * c1).to(tl.bfloat16) + (k0 * s1).to(tl.bfloat16)).to(tl.bfloat16)
    else:
        qo0 = ((q0 * c0).to(tl.float16) + (-(q1 * s0)).to(tl.float16)).to(tl.float16)
        qo1 = ((q1 * c1).to(tl.float16) + (q0 * s1).to(tl.float16)).to(tl.float16)
        ko0 = ((k0 * c0).to(tl.float16) + (-(k1 * s0)).to(tl.float16)).to(tl.float16)
        ko1 = ((k1 * c1).to(tl.float16) + (k0 * s1).to(tl.float16)).to(tl.float16)

    q0_out = tl.where(do_rope, qo0, q0)
    q1_out = tl.where(do_rope, qo1, q1)
    k0_out = tl.where(do_rope, ko0, k0)
    k1_out = tl.where(do_rope, ko1, k1)

    out_base = ((b * H + h) * N + n[:, None]) * D
    tl.store(q_out_ptr + out_base + hd[None, :], q0_out, mask=ok)
    tl.store(q_out_ptr + out_base + hd[None, :] + HALF_D, q1_out, mask=ok)
    tl.store(k_out_ptr + out_base + hd[None, :], k0_out, mask=ok)
    tl.store(k_out_ptr + out_base + hd[None, :] + HALF_D, k1_out, mask=ok)


def rope_qk(q: Tensor, k: Tensor, sin: Tensor, cos: Tensor) -> tuple[Tensor, Tensor]:
    batch, heads, tokens, head_dim = q.shape
    q_out = torch.empty((batch, heads, tokens, head_dim), device=q.device, dtype=q.dtype)
    k_out = torch.empty((batch, heads, tokens, head_dim), device=k.device, dtype=k.dtype)
    half_d = head_dim // 2
    block_hd = triton.next_power_of_2(half_d)
    block_n = 32 if batch * heads * triton.cdiv(tokens, 32) >= 128 else 16
    _rope_qk_kernel[(triton.cdiv(tokens, block_n), batch * heads)](
        q,
        k,
        sin,
        cos,
        q_out,
        k_out,
        *q.stride(),
        *k.stride(),
        *sin.stride(),
        *cos.stride(),
        heads,
        tokens,
        tokens - sin.shape[0],
        D=head_dim,
        HALF_D=half_d,
        BLOCK_HD=block_hd,
        BLOCK_N=block_n,
        TABLES_FP32=sin.dtype == torch.float32,
        TABLES_BF16=sin.dtype == torch.bfloat16,
        num_warps=4,
    )
    return q_out, k_out


# -- multi-scale deformable attention -------------------------------------------------------------------


@triton.jit
def _tap_corner(value_ptr, token_base, m, xi, yi, kw_i, kh_i, weight, ok, d, M: tl.constexpr, D: tl.constexpr):
    """One bilinear corner of a whole ``[BLOCK_Q, BLOCK_K]`` tap tile: gathers the ``[BLOCK_Q, BLOCK_K, D]``
    samples, scales them by the corner weight and reduces over the tap axis."""
    inside = ok & (xi >= 0) & (xi < kw_i[None, :]) & (yi >= 0) & (yi < kh_i[None, :])
    token = token_base + yi * kw_i[None, :] + xi
    ptrs = value_ptr + ((token * M + m) * D)[:, :, None] + d[None, None, :]
    sampled = tl.load(ptrs, mask=inside[:, :, None], other=0.0).to(tl.float32)
    return tl.sum(sampled * weight[:, :, None], axis=1)


@triton.jit
def _deformable_attention_kernel(
    value_ptr,
    offsets_ptr,
    weights_ptr,
    reference_ptr,
    shapes_ptr,
    out_ptr,
    tokens,
    queries,
    offsets_stride_b,
    offsets_stride_q,
    weights_stride_b,
    weights_stride_q,
    M: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    SOFTMAX: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    KTOT: tl.constexpr,
):
    """``BLOCK_K`` taps of every query in a ``BLOCK_Q`` tile at once: the offsets of the whole tap tile are loaded
    and turned into bilinear corner addresses up front, so each of the four corners is one wide gather."""
    pid_q = tl.program_id(0)
    pid_nm = tl.program_id(1)
    batch = pid_nm // M
    m = pid_nm % M
    q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    qmask = q < queries
    d = tl.arange(0, D)
    row = batch * queries + q
    batch_token = batch * tokens
    offsets_row = offsets_ptr + batch * offsets_stride_b + q * offsets_stride_q + m * (L * P * 2)
    weights_row = (
        weights_ptr + batch * weights_stride_b + q * weights_stride_q + m * (L * P)
    )[:, None]
    if SOFTMAX:  # softmax over the head's L * P logits (FP32): max pre-pass, normalized once at the end
        row_max = tl.full((BLOCK_Q,), -float("inf"), tl.float32)
        for pre in tl.static_range(KTOT // BLOCK_K):
            kpre = pre * BLOCK_K + tl.arange(0, BLOCK_K)
            pre_tile = tl.load(
                weights_row + kpre[None, :], mask=qmask[:, None] & (kpre < L * P)[None, :], other=-float("inf")
            ).to(tl.float32)
            row_max = tl.maximum(row_max, tl.max(pre_tile, axis=1))
        denominator = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    ref_x = tl.load(reference_ptr + row * 2, mask=qmask, other=0.0)
    ref_y = tl.load(reference_ptr + row * 2 + 1, mask=qmask, other=0.0)
    acc = tl.zeros((BLOCK_Q, D), dtype=tl.float32)
    for chunk in tl.range(0, KTOT // BLOCK_K):
        k = chunk * BLOCK_K + tl.arange(0, BLOCK_K)  # tap index over the flattened (level, point) window
        kvalid = k < L * P
        ok = qmask[:, None] & kvalid[None, :]
        level = k // P
        kh_i = tl.load(shapes_ptr + level * 3, mask=kvalid, other=1)
        kw_i = tl.load(shapes_ptr + level * 3 + 1, mask=kvalid, other=1)
        kstart = tl.load(shapes_ptr + level * 3 + 2, mask=kvalid, other=0)
        offsets_tile = offsets_row[:, None] + k[None, :] * 2
        off_x = tl.load(offsets_tile, mask=ok, other=0.0).to(tl.float32)
        off_y = tl.load(offsets_tile + 1, mask=ok, other=0.0).to(tl.float32)
        attn = tl.load(weights_row + k[None, :], mask=ok, other=0.0).to(tl.float32)
        if SOFTMAX:
            attn = tl.exp(attn - row_max[:, None])
            denominator += tl.sum(tl.where(ok, attn, 0.0), axis=1)
        # grid_sample(align_corners=False) of a (ref + offset / size) * 2 - 1 grid.
        px = ref_x[:, None] * kw_i[None, :].to(tl.float32) + off_x - 0.5
        py = ref_y[:, None] * kh_i[None, :].to(tl.float32) + off_y - 0.5
        x0f = tl.floor(px)
        y0f = tl.floor(py)
        lx = px - x0f
        ly = py - y0f
        x0 = x0f.to(tl.int32)
        y0 = y0f.to(tl.int32)
        token_base = batch_token + kstart[None, :]
        acc += _tap_corner(value_ptr, token_base, m, x0, y0, kw_i, kh_i, attn * (1 - lx) * (1 - ly), ok, d, M, D)
        acc += _tap_corner(value_ptr, token_base, m, x0 + 1, y0, kw_i, kh_i, attn * lx * (1 - ly), ok, d, M, D)
        acc += _tap_corner(value_ptr, token_base, m, x0, y0 + 1, kw_i, kh_i, attn * (1 - lx) * ly, ok, d, M, D)
        acc += _tap_corner(value_ptr, token_base, m, x0 + 1, y0 + 1, kw_i, kh_i, attn * lx * ly, ok, d, M, D)
    if SOFTMAX:
        acc = acc / tl.where(qmask, denominator, 1.0)[:, None]
    out_ptrs = out_ptr + ((row * M + m) * D)[:, None] + d[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=qmask[:, None])


@functools.lru_cache(maxsize=64)
def _shape_table(spatial_shapes: tuple[tuple[int, int], ...], device: torch.device) -> Tensor:
    rows, start = [], 0
    for h, w in spatial_shapes:
        rows.append((h, w, start))
        start += h * w
    return torch.tensor(rows, dtype=torch.int32, device=device)


def _query_strides(tensor: Tensor, inner: int) -> tuple[int, int]:
    """(batch, query) strides of a ``[N, Lq, ...]`` view whose trailing ``inner`` elements are contiguous."""
    if tensor[0, 0].reshape(-1).numel() != inner or not tensor[0, 0].is_contiguous():
        raise ValueError("per-query block must be contiguous")
    return tensor.stride(0), tensor.stride(1)


# 64 queries x D columns per program; the tap axis is walked in blocks of 4 with 5 pipelined stages.
DEFORMABLE_TILE = {"block_q": 64, "block_k": 4, "num_warps": 8, "num_stages": 5}


def deformable_attention(
    value: Tensor,
    offsets: Tensor,
    weights: Tensor,
    reference: Tensor,
    spatial_shapes: tuple[tuple[int, int], ...],
    softmax: bool = False,
) -> Tensor:
    """See ``flashim.ops.attention._deformable_attention_reference``. FP32 accumulation, output in value dtype.

    ``offsets`` / ``weights`` may be query-strided views (e.g. column slices of one fused projection)."""
    n, tokens, m, d = value.shape
    queries, levels, points = offsets.shape[1], offsets.shape[3], offsets.shape[4]
    value = value.contiguous()
    offsets_strides = _query_strides(offsets, m * levels * points * 2)
    weights_strides = _query_strides(weights, m * levels * points)
    reference = reference.float().contiguous()
    out = torch.empty(n, queries, m * d, dtype=value.dtype, device=value.device)
    block_q, block_k = DEFORMABLE_TILE["block_q"], DEFORMABLE_TILE["block_k"]
    ktot = triton.cdiv(levels * points, block_k) * block_k
    grid = (triton.cdiv(queries, block_q), n * m)
    _deformable_attention_kernel[grid](
        value,
        offsets,
        weights,
        reference,
        _shape_table(spatial_shapes, value.device),
        out,
        tokens,
        queries,
        *offsets_strides,
        *weights_strides,
        M=m,
        L=levels,
        P=points,
        D=d,
        SOFTMAX=softmax,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        KTOT=ktot,
        num_warps=DEFORMABLE_TILE["num_warps"],
        num_stages=DEFORMABLE_TILE["num_stages"],
    )
    return out

# -- interleaved-pair RoPE with per-batch tables (LightGlue) ---------------------------------------------


@triton.jit
def _rope_pairs_rows(src, s_b, s_h, s_n, dst, b, h, n, d, c0, c1, s0, s1, ok, out_off,
                     BLOCK_N: tl.constexpr, HALF_D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = src + b * s_b + h * s_h + n[:, None] * s_n
    value = tl.load(row + d[None, :], mask=ok, other=0.0).to(tl.float32)
    x0, x1 = tl.split(tl.reshape(value, (BLOCK_N, HALF_D, 2)))
    o0 = libdevice.add_rn(libdevice.mul_rn(x0, c0), libdevice.mul_rn(-x1, s0))
    o1 = libdevice.add_rn(libdevice.mul_rn(x1, c1), libdevice.mul_rn(x0, s1))
    out = tl.reshape(tl.join(o0, o1), (BLOCK_N, BLOCK_D))
    tl.store(dst + out_off, out.to(dst.dtype.element_ty), mask=ok)


@triton.jit
def _rope_qk_interleaved_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, q_out_ptr, k_out_ptr,
    qs_b, qs_h, qs_n, ks_b, ks_h, ks_n, ts_b, ts_n,
    H, N,
    D: tl.constexpr, BLOCK_D: tl.constexpr, HALF_D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """q and k of one (batch, head, token block) in one program: ``t * cos + rotate_pairs(t) * sin`` in FP32 with
    rounded (non-contracted) products and sum, bit-identical to the torch reference.

    Single vectorized contiguous load per tensor + in-register ``tl.split``/``tl.join`` (1.9-18.8x faster on
    sm_90 than loading ``d ^ 1`` as a non-contiguous gather)."""
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = (bh % H).to(tl.int64)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    ok = (n < N)[:, None] & (d < D)[None, :]
    t_off = b * ts_b + n[:, None] * ts_n + d[None, :]
    cos = tl.load(cos_ptr + t_off, mask=ok, other=0.0).to(tl.float32)  # the reference promotes them to FP32 too
    sin = tl.load(sin_ptr + t_off, mask=ok, other=0.0).to(tl.float32)
    c0, c1 = tl.split(tl.reshape(cos, (BLOCK_N, HALF_D, 2)))
    s0, s1 = tl.split(tl.reshape(sin, (BLOCK_N, HALF_D, 2)))
    out_off = ((b * H + h) * N + n[:, None]) * D + d[None, :]
    _rope_pairs_rows(q_ptr, qs_b, qs_h, qs_n, q_out_ptr, b, h, n, d, c0, c1, s0, s1, ok, out_off,
                     BLOCK_N, HALF_D, BLOCK_D)
    _rope_pairs_rows(k_ptr, ks_b, ks_h, ks_n, k_out_ptr, b, h, n, d, c0, c1, s0, s1, ok, out_off,
                     BLOCK_N, HALF_D, BLOCK_D)


def rope_qk_interleaved(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    batch, heads, tokens, dim = q.shape
    q_out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    k_out = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    block_d = max(2, triton.next_power_of_2(dim))
    # Smaller BLOCK_N for low B*H (e.g. eLoFTR B=1, H=1, N=1850) to saturate SMs.
    block_n = 16 if batch * heads * triton.cdiv(tokens, 32) < 128 else 32
    _rope_qk_interleaved_kernel[(triton.cdiv(tokens, block_n), batch * heads)](
        q, k, cos, sin, q_out, k_out,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), cos.stride(0), cos.stride(2),
        heads, tokens, D=dim, BLOCK_D=block_d, HALF_D=block_d // 2, BLOCK_N=block_n, num_warps=4,
    )
    return q_out, k_out


# -- fused QKV unpack + QK LayerNorm + interleaved RoPE -> contiguous HND --------------------------------

_ROUND_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


@triton.jit
def _round_dtype(val, ROUND: tl.constexpr):
    if ROUND == 1:
        return val.to(tl.bfloat16).to(tl.float32)
    if ROUND == 2:
        return val.to(tl.float16).to(tl.float32)
    return val


@triton.jit
def _layernorm_block(x, w, b, d_ok, eps, D: tl.constexpr, HAS_W: tl.constexpr, HAS_B: tl.constexpr,
                     ROUND: tl.constexpr):
    mean = tl.sum(x, axis=1) / D
    centered = tl.where(d_ok[None, :], x - mean[:, None], 0.0)
    var = tl.sum(centered * centered, axis=1) / D
    y = centered * tl.rsqrt(var + eps)[:, None]
    if HAS_W:
        y = y * w[None, :]
    if HAS_B:
        y = y + b[None, :]
    return _round_dtype(tl.where(d_ok[None, :], y, 0.0), ROUND)


@triton.jit
def _apply_rope_interleaved_block(x, c0, c1, s0, s1, BLOCK_N: tl.constexpr, HALF_D: tl.constexpr,
                                  BLOCK_D: tl.constexpr):
    x0, x1 = tl.split(tl.reshape(x, (BLOCK_N, HALF_D, 2)))
    o0 = libdevice.add_rn(libdevice.mul_rn(x0, c0), libdevice.mul_rn(-x1, s0))
    o1 = libdevice.add_rn(libdevice.mul_rn(x1, c1), libdevice.mul_rn(x0, s1))
    return tl.reshape(tl.join(o0, o1), (BLOCK_N, BLOCK_D))


@triton.jit
def _qkv_norm_rope_interleaved_kernel(
    qkv_ptr, qw_ptr, qb_ptr, kw_ptr, kb_ptr, cos_ptr, sin_ptr,
    q_out_ptr, k_out_ptr, v_out_ptr,
    qkv_sb, qkv_sn, cos_sb, cos_sn, sin_sb, sin_sn,
    H, N, eps, COS_B,
    D: tl.constexpr, BLOCK_D: tl.constexpr, HALF_D: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_QW: tl.constexpr, HAS_QB: tl.constexpr, HAS_KW: tl.constexpr, HAS_KB: tl.constexpr,
    ROUND: tl.constexpr,
):
    """One program per ``(b, h, n_block)``: read stride-3 ``(H, D, 3)`` QKV, apply Q/K LayerNorm, apply FP32
    interleaved-pair RoPE in registers, and write contiguous ``[B, H, N, D]`` Q, K, V."""
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = (bh % H).to(tl.int64)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    n_ok = n < N
    d_ok = d < D
    ok = n_ok[:, None] & d_ok[None, :]

    base = b * qkv_sb + n[:, None] * qkv_sn + h * (D * 3)
    d3 = d[None, :].to(tl.int64) * 3
    q_raw = tl.load(qkv_ptr + base + d3, mask=ok, other=0.0).to(tl.float32)
    k_raw = tl.load(qkv_ptr + base + d3 + 1, mask=ok, other=0.0).to(tl.float32)
    v_raw = tl.load(qkv_ptr + base + d3 + 2, mask=ok, other=0.0)

    qw = tl.load(qw_ptr + d, mask=d_ok, other=1.0).to(tl.float32) if HAS_QW else tl.full((BLOCK_D,), 1.0, tl.float32)
    qb = tl.load(qb_ptr + d, mask=d_ok, other=0.0).to(tl.float32) if HAS_QB else tl.zeros((BLOCK_D,), tl.float32)
    kw = tl.load(kw_ptr + d, mask=d_ok, other=1.0).to(tl.float32) if HAS_KW else tl.full((BLOCK_D,), 1.0, tl.float32)
    kb = tl.load(kb_ptr + d, mask=d_ok, other=0.0).to(tl.float32) if HAS_KB else tl.zeros((BLOCK_D,), tl.float32)

    q_norm = _layernorm_block(q_raw, qw, qb, d_ok, eps, D, HAS_QW, HAS_QB, ROUND)
    k_norm = _layernorm_block(k_raw, kw, kb, d_ok, eps, D, HAS_KW, HAS_KB, ROUND)

    tb = tl.where(COS_B > 1, b, 0)
    cos = tl.load(cos_ptr + tb * cos_sb + n[:, None] * cos_sn + d[None, :], mask=ok, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + tb * sin_sb + n[:, None] * sin_sn + d[None, :], mask=ok, other=0.0).to(tl.float32)
    c0, c1 = tl.split(tl.reshape(cos, (BLOCK_N, HALF_D, 2)))
    s0, s1 = tl.split(tl.reshape(sin, (BLOCK_N, HALF_D, 2)))

    q_rot = _apply_rope_interleaved_block(q_norm, c0, c1, s0, s1, BLOCK_N, HALF_D, BLOCK_D)
    k_rot = _apply_rope_interleaved_block(k_norm, c0, c1, s0, s1, BLOCK_N, HALF_D, BLOCK_D)

    out_off = ((b * H + h) * N + n[:, None]) * D + d[None, :]
    tl.store(q_out_ptr + out_off, q_rot.to(q_out_ptr.dtype.element_ty), mask=ok)
    tl.store(k_out_ptr + out_off, k_rot.to(k_out_ptr.dtype.element_ty), mask=ok)
    tl.store(v_out_ptr + out_off, v_raw, mask=ok)


def qkv_norm_rope_interleaved(
    qkv: Tensor,
    q_weight: Tensor | None,
    q_bias: Tensor | None,
    k_weight: Tensor | None,
    k_bias: Tensor | None,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    num_heads: int,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, tokens, three_c = qkv.shape
    dim = three_c // (3 * num_heads)
    q_out = torch.empty((batch, num_heads, tokens, dim), device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    block_d = triton.next_power_of_2(dim)
    block_n = 16
    _qkv_norm_rope_interleaved_kernel[(triton.cdiv(tokens, block_n), batch * num_heads)](
        qkv,
        q_weight if q_weight is not None else qkv,
        q_bias if q_bias is not None else qkv,
        k_weight if k_weight is not None else qkv,
        k_bias if k_bias is not None else qkv,
        cos,
        sin,
        q_out,
        k_out,
        v_out,
        qkv.stride(0),
        qkv.stride(1),
        cos.stride(0),
        cos.stride(1),
        sin.stride(0),
        sin.stride(1),
        num_heads,
        tokens,
        float(eps),
        cos.shape[0],
        D=dim,
        BLOCK_D=block_d,
        HALF_D=block_d // 2,
        BLOCK_N=block_n,
        HAS_QW=q_weight is not None,
        HAS_QB=q_bias is not None,
        HAS_KW=k_weight is not None,
        HAS_KB=k_bias is not None,
        ROUND=_ROUND_CODE[qkv.dtype],
        num_warps=4,
    )
    return q_out, k_out, v_out


@triton.jit
def _qk_norm_swap_heads_kernel(
    qk_ptr, v_ptr, w_ptr, b_ptr, q_out_ptr, k_swap_ptr, v_swap_ptr,
    qk_sb, qk_sn, v_sb, v_sn,
    HALF_B, H, N, eps,
    D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    HAS_W: tl.constexpr, HAS_B: tl.constexpr, ROUND: tl.constexpr,
):
    """Per-head LayerNorm on ``qk [2B, N, H*D]`` and batch-half swap of ``q`` and ``v`` into contiguous
    ``[2B, H, N, D]`` tensors in one pass."""
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = (bh % H).to(tl.int64)
    b_swap = tl.where(b < HALF_B, b + HALF_B, b - HALF_B)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    n_ok = n < N
    d_ok = d < D
    ok = n_ok[:, None] & d_ok[None, :]

    qk_raw = tl.load(qk_ptr + b * qk_sb + n[:, None] * qk_sn + h * D + d[None, :], mask=ok, other=0.0).to(tl.float32)
    v_raw = tl.load(v_ptr + b * v_sb + n[:, None] * v_sn + h * D + d[None, :], mask=ok, other=0.0)
    w = tl.load(w_ptr + d, mask=d_ok, other=1.0).to(tl.float32) if HAS_W else tl.full((BLOCK_D,), 1.0, tl.float32)
    bias = tl.load(b_ptr + d, mask=d_ok, other=0.0).to(tl.float32) if HAS_B else tl.zeros((BLOCK_D,), tl.float32)
    q_norm = _layernorm_block(qk_raw, w, bias, d_ok, eps, D, HAS_W, HAS_B, ROUND)
    q_typed = q_norm.to(q_out_ptr.dtype.element_ty)

    out_off = ((b * H + h) * N + n[:, None]) * D + d[None, :]
    swap_off = ((b_swap * H + h) * N + n[:, None]) * D + d[None, :]
    tl.store(q_out_ptr + out_off, q_typed, mask=ok)
    tl.store(k_swap_ptr + swap_off, q_typed, mask=ok)
    tl.store(v_swap_ptr + swap_off, v_raw, mask=ok)


def qk_norm_swap_heads(
    qk: Tensor,
    v: Tensor,
    qk_weight: Tensor | None,
    qk_bias: Tensor | None,
    eps: float,
    num_heads: int,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, tokens, channels = qk.shape
    dim = channels // num_heads
    q_out = torch.empty((batch, num_heads, tokens, dim), device=v.device, dtype=v.dtype)
    k_swap = torch.empty_like(q_out)
    v_swap = torch.empty_like(q_out)
    block_d = triton.next_power_of_2(dim)
    block_n = 16
    _qk_norm_swap_heads_kernel[(triton.cdiv(tokens, block_n), batch * num_heads)](
        qk,
        v,
        qk_weight if qk_weight is not None else qk,
        qk_bias if qk_bias is not None else qk,
        q_out,
        k_swap,
        v_swap,
        qk.stride(0),
        qk.stride(1),
        v.stride(0),
        v.stride(1),
        batch // 2,
        num_heads,
        tokens,
        float(eps),
        D=dim,
        BLOCK_D=block_d,
        BLOCK_N=block_n,
        HAS_W=qk_weight is not None,
        HAS_B=qk_bias is not None,
        ROUND=_ROUND_CODE[v.dtype],
        num_warps=4,
    )
    return q_out, k_swap, v_swap


# -- 2D axial RoPE (CroCo convention: [y1, y2, x1, x2]) -------------------------------------------------


@triton.jit
def _rope_2d_rows(src, s_b, s_h, s_n, dst, b, h, n, d, partner, sign, sin, cos, ok, out_off,
                  TABLES_FP32: tl.constexpr, TABLES_BF16: tl.constexpr):
    row = src + b * s_b + h * s_h + n[:, None] * s_n
    val = tl.load(row + d[None, :], mask=ok, other=0.0)
    rot = tl.load(row + partner[None, :], mask=ok, other=0.0)
    if TABLES_FP32:
        v = val.to(tl.float32)
        r = rot.to(tl.float32) * sign[None, :]
        out = libdevice.add_rn(libdevice.mul_rn(v, cos), libdevice.mul_rn(r, sin))
        tl.store(dst + out_off, out.to(dst.dtype.element_ty), mask=ok)
    elif TABLES_BF16:
        p1 = libdevice.mul_rn(val.to(tl.float32), cos.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        p2 = libdevice.mul_rn(rot.to(tl.float32) * sign[None, :], sin.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        out = libdevice.add_rn(p1, p2).to(tl.bfloat16)
        tl.store(dst + out_off, out.to(dst.dtype.element_ty), mask=ok)
    else:
        p1 = libdevice.mul_rn(val.to(tl.float32), cos.to(tl.float32)).to(tl.float16).to(tl.float32)
        p2 = libdevice.mul_rn(rot.to(tl.float32) * sign[None, :], sin.to(tl.float32)).to(tl.float16).to(tl.float32)
        out = libdevice.add_rn(p1, p2).to(tl.float16)
        tl.store(dst + out_off, out.to(dst.dtype.element_ty), mask=ok)


@triton.jit
def _rope_qk_2d_kernel(
    q_ptr, k_ptr, q_sin_ptr, q_cos_ptr, k_sin_ptr, k_cos_ptr, q_out_ptr, k_out_ptr,
    qs_b, qs_h, qs_n, ks_b, ks_h, ks_n,
    qsin_n, qcos_n, ksin_n, kcos_n,
    H, N,
    D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    SHARED_TABLES: tl.constexpr, TABLES_FP32: tl.constexpr, TABLES_BF16: tl.constexpr,
):
    """Apply CroCo 2D RoPE to ``q`` and ``k`` (same sequence length ``N``) in one launch."""
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = (bh % H).to(tl.int64)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    half: tl.constexpr = D // 2
    quarter: tl.constexpr = D // 4
    in_first = (d % half) < quarter
    partner = tl.where(in_first, d + quarter, d - quarter)
    sign = tl.where(in_first, -1.0, 1.0)
    ok = (n < N)[:, None] & (d < D)[None, :]
    q_sin = tl.load(q_sin_ptr + n[:, None] * qsin_n + d[None, :], mask=ok, other=0.0)
    q_cos = tl.load(q_cos_ptr + n[:, None] * qcos_n + d[None, :], mask=ok, other=0.0)
    out_off = ((b * H + h) * N + n[:, None]) * D + d[None, :]
    _rope_2d_rows(q_ptr, qs_b, qs_h, qs_n, q_out_ptr, b, h, n, d, partner, sign, q_sin, q_cos, ok, out_off,
                  TABLES_FP32, TABLES_BF16)
    if SHARED_TABLES:
        k_sin, k_cos = q_sin, q_cos
    else:
        k_sin = tl.load(k_sin_ptr + n[:, None] * ksin_n + d[None, :], mask=ok, other=0.0)
        k_cos = tl.load(k_cos_ptr + n[:, None] * kcos_n + d[None, :], mask=ok, other=0.0)
    _rope_2d_rows(k_ptr, ks_b, ks_h, ks_n, k_out_ptr, b, h, n, d, partner, sign, k_sin, k_cos, ok, out_off,
                  TABLES_FP32, TABLES_BF16)


@triton.jit
def _rope_2d_single_kernel(
    x_ptr, sin_ptr, cos_ptr, out_ptr,
    xs_b, xs_h, xs_n, sin_n, cos_n,
    H, N,
    D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
    TABLES_FP32: tl.constexpr, TABLES_BF16: tl.constexpr,
):
    """Apply CroCo 2D RoPE to one ``[B, H, N, D]`` tensor (cross-attention when ``Nq != Nk``)."""
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = (bh % H).to(tl.int64)
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    half: tl.constexpr = D // 2
    quarter: tl.constexpr = D // 4
    in_first = (d % half) < quarter
    partner = tl.where(in_first, d + quarter, d - quarter)
    sign = tl.where(in_first, -1.0, 1.0)
    ok = (n < N)[:, None] & (d < D)[None, :]
    sin = tl.load(sin_ptr + n[:, None] * sin_n + d[None, :], mask=ok, other=0.0)
    cos = tl.load(cos_ptr + n[:, None] * cos_n + d[None, :], mask=ok, other=0.0)
    out_off = ((b * H + h) * N + n[:, None]) * D + d[None, :]
    _rope_2d_rows(x_ptr, xs_b, xs_h, xs_n, out_ptr, b, h, n, d, partner, sign, sin, cos, ok, out_off,
                  TABLES_FP32, TABLES_BF16)


def rope_qk_2d(
    q: Tensor,
    k: Tensor,
    sin: Tensor,
    cos: Tensor,
    k_sin: Tensor | None = None,
    k_cos: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    batch, heads, nq, dim = q.shape
    nk = k.shape[2]
    q_out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    k_out = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    block_n = 64
    block_d = triton.next_power_of_2(dim)
    shared = k_sin is None
    ks = sin if shared else k_sin
    kc = cos if shared else k_cos
    tables_fp32 = sin.dtype == torch.float32
    tables_bf16 = sin.dtype == torch.bfloat16
    if nq == nk:
        _rope_qk_2d_kernel[(triton.cdiv(nq, block_n), batch * heads)](
            q, k, sin, cos, ks, kc, q_out, k_out,
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            sin.stride(0), cos.stride(0), ks.stride(0), kc.stride(0),
            heads, nq, D=dim, BLOCK_D=block_d, BLOCK_N=block_n,
            SHARED_TABLES=shared, TABLES_FP32=tables_fp32, TABLES_BF16=tables_bf16, num_warps=4,
        )
    else:
        _rope_2d_single_kernel[(triton.cdiv(nq, block_n), batch * heads)](
            q, sin, cos, q_out, q.stride(0), q.stride(1), q.stride(2), sin.stride(0), cos.stride(0),
            heads, nq, D=dim, BLOCK_D=block_d, BLOCK_N=block_n,
            TABLES_FP32=tables_fp32, TABLES_BF16=tables_bf16, num_warps=4,
        )
        _rope_2d_single_kernel[(triton.cdiv(nk, block_n), batch * heads)](
            k, ks, kc, k_out, k.stride(0), k.stride(1), k.stride(2), ks.stride(0), kc.stride(0),
            heads, nk, D=dim, BLOCK_D=block_d, BLOCK_N=block_n,
            TABLES_FP32=ks.dtype == torch.float32, TABLES_BF16=ks.dtype == torch.bfloat16, num_warps=4,
        )
    return q_out, k_out


# -- registrations ---------------------------------------------------------------------------------------

_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


def _rope_eligible(q: Tensor, k: Tensor, sin: Tensor, cos: Tensor) -> bool:
    if torch.is_grad_enabled() or q.ndim != 4 or k.shape != q.shape:
        return False
    if sin.ndim != 2 or sin.shape != cos.shape or sin.dtype != cos.dtype:
        return False
    if q.dtype not in _FLOATS or k.dtype not in _FLOATS or sin.dtype not in _FLOATS:
        return False
    # Low-precision tables require q/k already in the table dtype (no promotion).
    if sin.dtype != torch.float32 and (q.dtype != sin.dtype or k.dtype != sin.dtype):
        return False
    head_dim = q.shape[-1]
    return 0 < sin.shape[0] <= q.shape[2] and head_dim == sin.shape[1] and head_dim % 2 == 0


ops.rope_qk.register("triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_rope_eligible)(rope_qk)


def _rope_2d_eligible(
    q: Tensor,
    k: Tensor,
    sin: Tensor,
    cos: Tensor,
    k_sin: Tensor | None = None,
    k_cos: Tensor | None = None,
) -> bool:
    if torch.is_grad_enabled() or q.ndim != 4 or k.ndim != 4:
        return False
    if q.shape[0] != k.shape[0] or q.shape[1] != k.shape[1] or q.shape[3] != k.shape[3]:
        return False
    dim = q.shape[3]
    if dim % 4 != 0 or dim > 256 or q.stride(-1) != 1 or k.stride(-1) != 1:
        return False
    if q.dtype not in _FLOATS or k.dtype not in _FLOATS:
        return False
    if sin.ndim != 2 or cos.ndim != 2 or sin.shape != (q.shape[2], dim) or cos.shape != sin.shape:
        return False
    if sin.dtype != cos.dtype or sin.dtype not in _FLOATS or sin.stride(-1) != 1 or cos.stride(-1) != 1:
        return False
    if sin.dtype != torch.float32 and (q.dtype != sin.dtype or (k_sin is None and k.dtype != sin.dtype)):
        return False
    if k_sin is None:
        return q.shape[2] == k.shape[2]
    if k_cos is None or k_sin.ndim != 2 or k_cos.ndim != 2:
        return False
    if k_sin.shape != (k.shape[2], dim) or k_cos.shape != k_sin.shape:
        return False
    if k_sin.dtype != k_cos.dtype or k_sin.dtype not in _FLOATS or k_sin.stride(-1) != 1 or k_cos.stride(-1) != 1:
        return False
    return k_sin.dtype == torch.float32 or k.dtype == k_sin.dtype


ops.rope_qk_2d.register("triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_rope_2d_eligible)(
    rope_qk_2d
)


def _rope_interleaved_eligible(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> bool:
    return (
        not torch.is_grad_enabled()
        and q.ndim == 4
        and k.shape == q.shape
        and q.dtype in _FLOATS
        and k.dtype in _FLOATS
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and cos.dtype == sin.dtype
        and cos.dtype in _FLOATS
        and cos.shape == sin.shape == (q.shape[0], 1, q.shape[2], q.shape[3])
        and cos.stride() == sin.stride()
        and cos.stride(-1) == 1
        and q.shape[-1] % 2 == 0
        and q.shape[-1] <= 256
    )


ops.rope_qk_interleaved.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_rope_interleaved_eligible
)(rope_qk_interleaved)


def _qkv_norm_rope_eligible(qkv, qw, qb, kw, kb, eps, cos, sin, num_heads) -> bool:
    if torch.is_grad_enabled() or qkv.ndim != 3 or qkv.dtype not in _FLOATS or qkv.stride(-1) != 1:
        return False
    b, n, c3 = qkv.shape
    if c3 % (3 * num_heads) != 0:
        return False
    dim = c3 // (3 * num_heads)
    return (
        dim % 2 == 0
        and 2 <= dim <= 256
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, b)
        and cos.shape[1] == n
        and cos.shape[2] == dim
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
        and cos.dtype in _FLOATS
        and sin.dtype in _FLOATS
        and (qw is None or qw.is_contiguous())
        and (qb is None or qb.is_contiguous())
        and (kw is None or kw.is_contiguous())
        and (kb is None or kb.is_contiguous())
    )


ops.qkv_norm_rope_interleaved.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_qkv_norm_rope_eligible
)(qkv_norm_rope_interleaved)


def _qk_norm_swap_eligible(qk, v, qkw, qkb, eps, num_heads) -> bool:
    if torch.is_grad_enabled() or qk.ndim != 3 or qk.shape != v.shape:
        return False
    b, _, c = qk.shape
    if b % 2 != 0 or b == 0 or c % num_heads != 0:
        return False
    dim = c // num_heads
    return (
        1 <= dim <= 256
        and qk.dtype in _FLOATS
        and v.dtype in _FLOATS
        and qk.stride(-1) == 1
        and v.stride(-1) == 1
        and (qkw is None or qkw.is_contiguous())
        and (qkb is None or qkb.is_contiguous())
    )


ops.qk_norm_swap_heads.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_qk_norm_swap_eligible
)(qk_norm_swap_heads)


def _last_index(t: Tensor) -> int:
    """Largest element offset a strided view touches (plus one): the kernel addresses with 32-bit integers."""
    total = 1
    for size, stride in zip(t.shape, t.stride()):
        total += (size - 1) * stride
    return total


def _deformable_eligible(value, offsets, weights, reference, spatial_shapes, softmax=False) -> bool:
    if torch.is_grad_enabled() and any(t.requires_grad for t in (value, offsets, weights, reference)):
        return False  # forward-only kernel
    if value.ndim != 4 or offsets.ndim != 6 or weights.ndim != 5:
        return False
    return (
        value.dtype in _FLOATS
        and value.shape[-1] in (8, 16, 32, 64, 128)
        and _last_index(value) < 2**31  # 32-bit addressing in the kernel
        and _last_index(offsets) < 2**31
        and _last_index(weights) < 2**31
        and _last_index(reference) < 2**31
        and offsets.shape[3] == len(spatial_shapes)
        and value.shape[1] == sum(h * w for h, w in spatial_shapes)
        and offsets[0, 0].is_contiguous()
        and weights[0, 0].is_contiguous()
    )


@ops.deformable_attention.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_deformable_eligible
)
def _deformable_attention_impl(value, offsets, weights, reference, spatial_shapes, softmax=False) -> Tensor:
    flat = [size for shape in spatial_shapes for size in shape]
    return _deformable_attention_op(value, offsets, weights, reference, flat, softmax)


# Opaque to torch.compile (no tracing into the launcher; strided offset/weight views pass through as-is).
@torch.library.custom_op("flashim::deformable_attention", mutates_args=())
def _deformable_attention_op(
    value: Tensor, offsets: Tensor, weights: Tensor, reference: Tensor, shapes: list[int], softmax: bool
) -> Tensor:
    spatial_shapes = tuple((shapes[i], shapes[i + 1]) for i in range(0, len(shapes), 2))
    return deformable_attention(value, offsets, weights, reference, spatial_shapes, softmax)


@_deformable_attention_op.register_fake
def _(value, offsets, weights, reference, shapes, softmax):
    n, queries, m, d = value.shape[0], offsets.shape[1], value.shape[2], value.shape[3]
    return value.new_empty(n, queries, m * d)


# -- short-window SDPA (L <= 64, D <= 32, high batch*heads; avoids FlashAttention's 128x128 tile padding) -


@triton.jit
def _short_window_sdpa_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    qs_b,
    qs_h,
    qs_l,
    ks_b,
    ks_h,
    ks_l,
    vs_b,
    vs_h,
    vs_l,
    os_b,
    os_h,
    os_l,
    H,
    L_Q,
    L_KV,
    scale,
    D: tl.constexpr,
    BLOCK_LQ: tl.constexpr,
    BLOCK_LKV: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    b = bh // H
    h = bh - b * H
    lq_idx = tl.arange(0, BLOCK_LQ)
    lkv_idx = tl.arange(0, BLOCK_LKV)
    d_idx = tl.arange(0, BLOCK_D)
    lq_ok = lq_idx < L_Q
    lkv_ok = lkv_idx < L_KV
    d_ok = d_idx < D
    q_mask = lq_ok[:, None] & d_ok[None, :]
    kv_mask = lkv_ok[:, None] & d_ok[None, :]

    q = tl.load(q_ptr + b * qs_b + h * qs_h + lq_idx[:, None] * qs_l + d_idx[None, :], mask=q_mask, other=0.0)
    k = tl.load(k_ptr + b * ks_b + h * ks_h + lkv_idx[:, None] * ks_l + d_idx[None, :], mask=kv_mask, other=0.0)
    v = tl.load(v_ptr + b * vs_b + h * vs_h + lkv_idx[:, None] * vs_l + d_idx[None, :], mask=kv_mask, other=0.0)

    scores = tl.dot(q, tl.trans(k)) * scale
    scores = tl.where(lkv_ok[None, :], scores, -float("inf"))
    scores = scores - tl.max(scores, axis=1)[:, None]
    p = tl.exp(scores)
    p = p / tl.sum(p, axis=1)[:, None]
    out = tl.dot(p.to(q.dtype), v)
    tl.store(out_ptr + b * os_b + h * os_h + lq_idx[:, None] * os_l + d_idx[None, :], out.to(q.dtype), mask=q_mask)


def short_window_sdpa(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    batch, heads, l_q, head_dim = q.shape
    l_kv = k.shape[2]
    # Output in [B, L_q, H, D].transpose(1, 2) layout so caller's .transpose(1, 2).reshape(B, L_q, H*D) is zero-copy.
    out = torch.empty((batch, l_q, heads, head_dim), device=q.device, dtype=q.dtype).transpose(1, 2)
    block_lq = max(16, triton.next_power_of_2(l_q))
    block_lkv = max(16, triton.next_power_of_2(l_kv))
    block_d = max(16, triton.next_power_of_2(head_dim))
    num_warps = 2 if max(block_lq, block_lkv) <= 32 else 4
    _short_window_sdpa_kernel[(batch * heads,)](
        q,
        k,
        v,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        heads,
        l_q,
        l_kv,
        head_dim**-0.5,
        D=head_dim,
        BLOCK_LQ=block_lq,
        BLOCK_LKV=block_lkv,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


def _short_window_sdpa_eligible(q: Tensor, k: Tensor, v: Tensor) -> bool:
    return (
        not torch.is_grad_enabled()
        and q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and q.shape[:2] == k.shape[:2] == v.shape[:2]
        and q.shape[3] == k.shape[3] == v.shape[3]
        and k.shape[2] == v.shape[2]
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and 0 < q.shape[2] <= 64
        and 0 < k.shape[2] <= 64
        and 0 < q.shape[3] <= 32
        and q.shape[0] * q.shape[1] >= 256
    )


ops.sdpa.register(
    "triton_short_window", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_short_window_sdpa_eligible
)(short_window_sdpa)


# -- shared-QK bidirectional cross-attention (short windows) ----------------------------------------------


@triton.jit
def _bidirectional_cross_attn_kernel(
    qk0_ptr,
    qk1_ptr,
    v0_ptr,
    v1_ptr,
    out0_ptr,
    out1_ptr,
    s0_m,
    s0_l,
    s1_m,
    s1_l,
    v0_m,
    v0_l,
    v1_m,
    v1_l,
    o0_m,
    o0_l,
    o1_m,
    o1_l,
    H,
    L0,
    L1,
    scale,
    D: tl.constexpr,
    BLOCK_L0: tl.constexpr,
    BLOCK_L1: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    mh = tl.program_id(0).to(tl.int64)
    m = mh // H
    h = mh - m * H
    h_off = h * D
    l0 = tl.arange(0, BLOCK_L0)
    l1 = tl.arange(0, BLOCK_L1)
    d = tl.arange(0, BLOCK_D)
    m0 = l0 < L0
    m1 = l1 < L1
    md = d < D

    qk0 = tl.load(qk0_ptr + m * s0_m + l0[:, None] * s0_l + h_off + d[None, :], mask=m0[:, None] & md[None, :], other=0.0)
    qk1 = tl.load(qk1_ptr + m * s1_m + l1[:, None] * s1_l + h_off + d[None, :], mask=m1[:, None] & md[None, :], other=0.0)
    v0 = tl.load(v0_ptr + m * v0_m + l0[:, None] * v0_l + h_off + d[None, :], mask=m0[:, None] & md[None, :], other=0.0)
    v1 = tl.load(v1_ptr + m * v1_m + l1[:, None] * v1_l + h_off + d[None, :], mask=m1[:, None] & md[None, :], other=0.0)

    sim = tl.dot(qk0, tl.trans(qk1)) * scale

    s01 = tl.where(m1[None, :], sim, -float("inf"))
    s01 = s01 - tl.max(s01, axis=1)[:, None]
    p01 = tl.exp(s01)
    p01 = p01 / tl.sum(p01, axis=1)[:, None]
    out0 = tl.dot(p01.to(v1.dtype), v1)
    tl.store(
        out0_ptr + m * o0_m + l0[:, None] * o0_l + h_off + d[None, :],
        out0.to(v1.dtype),
        mask=m0[:, None] & md[None, :],
    )

    s10 = tl.where(m0[:, None], sim, -float("inf"))
    s10 = s10 - tl.max(s10, axis=0)[None, :]
    p10 = tl.exp(s10)
    p10 = p10 / tl.sum(p10, axis=0)[None, :]
    out1 = tl.dot(tl.trans(p10).to(v0.dtype), v0)
    tl.store(
        out1_ptr + m * o1_m + l1[:, None] * o1_l + h_off + d[None, :],
        out1.to(v0.dtype),
        mask=m1[:, None] & md[None, :],
    )


def bidirectional_cross_attention(
    qk0: Tensor, qk1: Tensor, v0: Tensor, v1: Tensor, num_heads: int
) -> tuple[Tensor, Tensor]:
    m, l0, c = qk0.shape
    l1 = qk1.shape[1]
    d = c // num_heads
    if m == 0:
        return torch.empty_like(v0), torch.empty_like(v1)
    out0 = torch.empty((m, l0, c), device=v0.device, dtype=v0.dtype)
    out1 = torch.empty((m, l1, c), device=v1.device, dtype=v1.dtype)
    block_l0 = max(16, triton.next_power_of_2(l0))
    block_l1 = max(16, triton.next_power_of_2(l1))
    block_d = max(16, triton.next_power_of_2(d))
    num_warps = 2 if max(block_l0, block_l1) <= 32 else 4
    _bidirectional_cross_attn_kernel[(m * num_heads,)](
        qk0,
        qk1,
        v0,
        v1,
        out0,
        out1,
        qk0.stride(0),
        qk0.stride(1),
        qk1.stride(0),
        qk1.stride(1),
        v0.stride(0),
        v0.stride(1),
        v1.stride(0),
        v1.stride(1),
        out0.stride(0),
        out0.stride(1),
        out1.stride(0),
        out1.stride(1),
        num_heads,
        l0,
        l1,
        d**-0.5,
        D=d,
        BLOCK_L0=block_l0,
        BLOCK_L1=block_l1,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out0, out1


def _bidirectional_cross_attn_eligible(qk0: Tensor, qk1: Tensor, v0: Tensor, v1: Tensor, num_heads: int) -> bool:
    if torch.is_grad_enabled() or qk0.ndim != 3 or qk1.ndim != 3 or v0.shape != qk0.shape or v1.shape != qk1.shape:
        return False
    if qk0.dtype not in (torch.bfloat16, torch.float16) or not (qk0.dtype == qk1.dtype == v0.dtype == v1.dtype):
        return False
    if not all(t.stride(-1) == 1 for t in (qk0, qk1, v0, v1)):
        return False
    d = qk0.shape[2] // num_heads
    return qk0.shape[2] % num_heads == 0 and 0 < qk0.shape[1] <= 64 and 0 < qk1.shape[1] <= 64 and 0 < d <= 32


ops.bidirectional_cross_attention.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_bidirectional_cross_attn_eligible
)(bidirectional_cross_attention)


# -- ELU+1 linear attention ------------------------------------------------------------------------------


_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _elu_p1(x):
    """``elu(x) + 1``: ``x + 1`` for ``x > 0`` else a single ``ex2`` of the clamped argument."""
    return tl.where(x > 0.0, x + 1.0, tl.exp2(tl.minimum(x, 0.0) * _LOG2E))


@triton.jit
def _linear_attn_small_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    qs_n, qs_l, qs_h, ks_n, ks_s, ks_h, vs_n, vs_s, vs_h,
    H, L, S, eps,
    D: tl.constexpr, V: tl.constexpr,
    BLOCK_L: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_V: tl.constexpr,
    BF16_DOT: tl.constexpr,
):
    """Single-pass ELU+1 linear attention for short sequences (``L, S <= 64``, e.g. LoFTR fine 5x5 windows)."""
    nh = tl.program_id(0)
    n = (nh // H).to(tl.int64)
    h = (nh % H).to(tl.int64)
    l_idx = tl.arange(0, BLOCK_L)
    s_idx = tl.arange(0, BLOCK_S)
    d_idx = tl.arange(0, BLOCK_D)
    v_idx = tl.arange(0, BLOCK_V)
    l_ok = l_idx < L
    s_ok = s_idx < S
    d_ok = d_idx < D
    v_ok = v_idx < V

    k_ptrs = k_ptr + n * ks_n + h * ks_h + s_idx[:, None].to(tl.int64) * ks_s + d_idx[None, :]
    v_ptrs = v_ptr + n * vs_n + h * vs_h + s_idx[:, None].to(tl.int64) * vs_s + v_idx[None, :]
    k = tl.load(k_ptrs, mask=s_ok[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
    v = tl.load(v_ptrs, mask=s_ok[:, None] & v_ok[None, :], other=0.0).to(tl.float32)
    # elu(x) + 1 = x + 1 for x > 0 else exp(x), overwriting the loaded tile; padded positions become 0.
    k = tl.where(s_ok[:, None] & d_ok[None, :], _elu_p1(k), 0.0)
    k_sum = tl.sum(k, axis=0)
    if BF16_DOT:
        kv = tl.dot(tl.trans(k.to(tl.bfloat16)), v.to(tl.bfloat16))
    else:
        kv = tl.dot(tl.trans(k), v, input_precision="ieee")

    q_ptrs = q_ptr + n * qs_n + h * qs_h + l_idx[:, None].to(tl.int64) * qs_l + d_idx[None, :]
    q = tl.load(q_ptrs, mask=l_ok[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
    q = tl.where(l_ok[:, None] & d_ok[None, :], _elu_p1(q), 0.0)
    denom = tl.sum(q * k_sum[None, :], axis=1) + eps
    if BF16_DOT:
        acc = tl.dot(q.to(tl.bfloat16), kv.to(tl.bfloat16))
    else:
        acc = tl.dot(q, kv, input_precision="ieee")
    # ``kv`` holds the unscaled ``K^T V``, so the reference's ``/ S`` and ``* S`` cancel.
    out = acc / denom[:, None]
    out_ptrs = out_ptr + ((n * L + l_idx[:, None].to(tl.int64)) * H + h) * V + v_idx[None, :]
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=l_ok[:, None] & v_ok[None, :])


@triton.jit
def _linear_attn_kv_split_kernel(
    k_ptr, v_ptr, partial_kv_ptr, partial_ksum_ptr,
    ks_n, ks_s, ks_h, vs_n, vs_s, vs_h,
    H, S, NUM_SPLITS,
    D: tl.constexpr, V: tl.constexpr,
    BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_V: tl.constexpr,
    BF16_DOT: tl.constexpr,
):
    """Split-S accumulation of ``k_sum = sum_s (elu(k) + 1)`` and ``kv = sum_s (elu(k) + 1)^T (v / S)``."""
    nh = tl.program_id(0)
    split = tl.program_id(1)
    n = (nh // H).to(tl.int64)
    h = (nh % H).to(tl.int64)
    d_idx = tl.arange(0, BLOCK_D)
    v_idx = tl.arange(0, BLOCK_V)
    d_ok = d_idx < D
    v_ok = v_idx < V

    k_sum = tl.zeros((BLOCK_D,), dtype=tl.float32)
    kv = tl.zeros((BLOCK_D, BLOCK_V), dtype=tl.float32)
    k_base = k_ptr + n * ks_n + h * ks_h
    v_base = v_ptr + n * vs_n + h * vs_h

    step = NUM_SPLITS * BLOCK_S
    for s0 in range(split * BLOCK_S, S, step):
        s_idx = s0 + tl.arange(0, BLOCK_S)
        s_ok = s_idx < S
        k = tl.load(k_base + s_idx[:, None].to(tl.int64) * ks_s + d_idx[None, :], mask=s_ok[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
        v = tl.load(v_base + s_idx[:, None].to(tl.int64) * vs_s + v_idx[None, :], mask=s_ok[:, None] & v_ok[None, :], other=0.0).to(tl.float32)
        k = tl.where(s_ok[:, None] & d_ok[None, :], _elu_p1(k), 0.0)
        k_sum += tl.sum(k, axis=0)
        if BF16_DOT:
            kv = tl.dot(tl.trans(k.to(tl.bfloat16)), v.to(tl.bfloat16), kv)
        else:
            kv += tl.dot(tl.trans(k), v, input_precision="ieee")

    slot = nh.to(tl.int64) * NUM_SPLITS + split
    tl.store(partial_ksum_ptr + slot * BLOCK_D + d_idx, k_sum, mask=d_ok)
    tl.store(
        partial_kv_ptr + slot * (BLOCK_D * BLOCK_V) + d_idx[:, None] * BLOCK_V + v_idx[None, :],
        kv,
        mask=d_ok[:, None] & v_ok[None, :],
    )


@triton.jit
def _linear_attn_reduce_kernel(
    partial_kv_ptr, partial_ksum_ptr, kv_ptr, ksum_ptr,
    NUM_SPLITS, BLOCK_D: tl.constexpr, BLOCK_V: tl.constexpr,
):
    nh = tl.program_id(0).to(tl.int64)
    d_idx = tl.arange(0, BLOCK_D)
    v_idx = tl.arange(0, BLOCK_V)
    k_sum = tl.zeros((BLOCK_D,), dtype=tl.float32)
    kv = tl.zeros((BLOCK_D, BLOCK_V), dtype=tl.float32)
    for split in range(NUM_SPLITS):
        slot = nh * NUM_SPLITS + split
        k_sum += tl.load(partial_ksum_ptr + slot * BLOCK_D + d_idx)
        kv += tl.load(partial_kv_ptr + slot * (BLOCK_D * BLOCK_V) + d_idx[:, None] * BLOCK_V + v_idx[None, :])
    tl.store(ksum_ptr + nh * BLOCK_D + d_idx, k_sum)
    tl.store(kv_ptr + nh * (BLOCK_D * BLOCK_V) + d_idx[:, None] * BLOCK_V + v_idx[None, :], kv)


@triton.jit
def _linear_attn_q_kernel(
    q_ptr, kv_ptr, ksum_ptr, out_ptr,
    qs_n, qs_l, qs_h,
    H, L, eps,
    D: tl.constexpr, V: tl.constexpr,
    BLOCK_L: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_V: tl.constexpr,
    BF16_DOT: tl.constexpr,
):
    """``(elu(q) + 1) @ kv / ((elu(q) + 1) . k_sum + eps)`` in one fused pass over ``q`` (``kv`` unscaled)."""
    nh = tl.program_id(0)
    pid_l = tl.program_id(1)
    n = (nh // H).to(tl.int64)
    h = (nh % H).to(tl.int64)
    l_idx = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    d_idx = tl.arange(0, BLOCK_D)
    v_idx = tl.arange(0, BLOCK_V)
    l_ok = l_idx < L
    d_ok = d_idx < D
    v_ok = v_idx < V

    k_sum = tl.load(ksum_ptr + nh.to(tl.int64) * BLOCK_D + d_idx, mask=d_ok, other=0.0)
    kv = tl.load(
        kv_ptr + nh.to(tl.int64) * (BLOCK_D * BLOCK_V) + d_idx[:, None] * BLOCK_V + v_idx[None, :],
        mask=d_ok[:, None] & v_ok[None, :],
        other=0.0,
    )
    q_ptrs = q_ptr + n * qs_n + h * qs_h + l_idx[:, None].to(tl.int64) * qs_l + d_idx[None, :]
    q = tl.load(q_ptrs, mask=l_ok[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
    q = tl.where(l_ok[:, None] & d_ok[None, :], _elu_p1(q), 0.0)
    denom = tl.sum(q * k_sum[None, :], axis=1) + eps
    if BF16_DOT:
        acc = tl.dot(q.to(tl.bfloat16), kv.to(tl.bfloat16))
    else:
        acc = tl.dot(q, kv, input_precision="ieee")
    out = acc / denom[:, None]
    out_ptrs = out_ptr + ((n * L + l_idx[:, None].to(tl.int64)) * H + h) * V + v_idx[None, :]
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=l_ok[:, None] & v_ok[None, :])


@triton.jit
def _linear_attn_q_fused_reduce_kernel(
    q_ptr, partial_kv_ptr, partial_ksum_ptr, out_ptr,
    qs_n, qs_l, qs_h,
    H, L, eps,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr, V: tl.constexpr,
    BLOCK_L: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_V: tl.constexpr,
    BF16_DOT: tl.constexpr,
):
    """Fused split reduction + ``(elu(q) + 1) @ kv / ((elu(q) + 1) . k_sum + eps)`` (saves 1 launch + 2 allocs
    for moderate sequence lengths such as XoFTR 4720 and LoFTR 8190)."""
    nh = tl.program_id(0)
    pid_l = tl.program_id(1)
    n = (nh // H).to(tl.int64)
    h = (nh % H).to(tl.int64)
    l_idx = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    d_idx = tl.arange(0, BLOCK_D)
    v_idx = tl.arange(0, BLOCK_V)
    l_ok = l_idx < L
    d_ok = d_idx < D
    v_ok = v_idx < V

    k_sum = tl.zeros((BLOCK_D,), dtype=tl.float32)
    kv = tl.zeros((BLOCK_D, BLOCK_V), dtype=tl.float32)
    base_slot = nh.to(tl.int64) * NUM_SPLITS
    for split in tl.static_range(NUM_SPLITS):
        slot = base_slot + split
        k_sum += tl.load(partial_ksum_ptr + slot * BLOCK_D + d_idx, mask=d_ok, other=0.0)
        kv += tl.load(
            partial_kv_ptr + slot * (BLOCK_D * BLOCK_V) + d_idx[:, None] * BLOCK_V + v_idx[None, :],
            mask=d_ok[:, None] & v_ok[None, :],
            other=0.0,
        )

    q_ptrs = q_ptr + n * qs_n + h * qs_h + l_idx[:, None].to(tl.int64) * qs_l + d_idx[None, :]
    q = tl.load(q_ptrs, mask=l_ok[:, None] & d_ok[None, :], other=0.0).to(tl.float32)
    q = tl.where(l_ok[:, None] & d_ok[None, :], _elu_p1(q), 0.0)
    denom = tl.sum(q * k_sum[None, :], axis=1) + eps
    if BF16_DOT:
        acc = tl.dot(q.to(tl.bfloat16), kv.to(tl.bfloat16))
    else:
        acc = tl.dot(q, kv, input_precision="ieee")
    out = acc / denom[:, None]
    out_ptrs = out_ptr + ((n * L + l_idx[:, None].to(tl.int64)) * H + h) * V + v_idx[None, :]
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=l_ok[:, None] & v_ok[None, :])


def elu_linear_attention(
    q: Tensor, k: Tensor, v: Tensor, eps: float = 1e-6, gemm_dtype: torch.dtype | None = None
) -> Tensor:
    """Fused ELU+1 linear attention ``[N, L, H, D]`` x ``[N, S, H, D]`` x ``[N, S, H, V]`` -> ``[N, L, H, V]``."""
    n, seq_l, heads, d = q.shape
    seq_s, v_dim = k.shape[1], v.shape[3]
    device = q.device
    out = torch.empty((n, seq_l, heads, v_dim), device=device, dtype=q.dtype)
    if seq_l == 0 or seq_s == 0:
        return out.zero_()

    block_d = max(16, triton.next_power_of_2(d))
    block_v = max(16, triton.next_power_of_2(v_dim))
    bf16_dot = gemm_dtype == torch.bfloat16

    if seq_l <= 64 and seq_s <= 64:
        block_l = max(16, triton.next_power_of_2(seq_l))
        block_s = max(16, triton.next_power_of_2(seq_s))
        _linear_attn_small_kernel[(n * heads,)](
            q, k, v, out,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            heads, seq_l, seq_s, float(eps),
            D=d, V=v_dim, BLOCK_L=block_l, BLOCK_S=block_s, BLOCK_D=block_d, BLOCK_V=block_v,
            BF16_DOT=bf16_dot, num_warps=4,
        )
        return out

    # Measured on H800 (sm_90): BLOCK_S=128, max_splits=16 with reduce fused into Q kernel for L <= 12288
    # (1.13x on XoFTR 4720, 1.17x on LoFTR 8190); separate reduce for larger L (1.04x on LoFTR 29800).
    block_s = 128 if (bf16_dot and max(block_d, block_v) <= 32) else 64
    block_l = 64 if (not bf16_dot and max(block_d, block_v) > 32) else 128
    max_splits = 16 if n * heads <= 16 else 8
    num_splits = max(1, min(triton.cdiv(seq_s, block_s), max_splits))

    if num_splits == 1:
        kv = torch.empty((n * heads, block_d, block_v), device=device, dtype=torch.float32)
        k_sum = torch.empty((n * heads, block_d), device=device, dtype=torch.float32)
        _linear_attn_kv_split_kernel[(n * heads, 1)](
            k, v, kv, k_sum,
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            heads, seq_s, 1,
            D=d, V=v_dim, BLOCK_S=block_s, BLOCK_D=block_d, BLOCK_V=block_v,
            BF16_DOT=bf16_dot, num_warps=4,
        )
        _linear_attn_q_kernel[(n * heads, triton.cdiv(seq_l, block_l))](
            q, kv, k_sum, out,
            q.stride(0), q.stride(1), q.stride(2),
            heads, seq_l, float(eps),
            D=d, V=v_dim, BLOCK_L=block_l, BLOCK_D=block_d, BLOCK_V=block_v,
            BF16_DOT=bf16_dot, num_warps=4,
        )
        return out

    partial_kv = torch.empty((n * heads, num_splits, block_d, block_v), device=device, dtype=torch.float32)
    partial_ksum = torch.empty((n * heads, num_splits, block_d), device=device, dtype=torch.float32)
    _linear_attn_kv_split_kernel[(n * heads, num_splits)](
        k, v, partial_kv, partial_ksum,
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        heads, seq_s, num_splits,
        D=d, V=v_dim, BLOCK_S=block_s, BLOCK_D=block_d, BLOCK_V=block_v,
        BF16_DOT=bf16_dot, num_warps=4,
    )
    if seq_l <= 12288 and num_splits <= 16:
        _linear_attn_q_fused_reduce_kernel[(n * heads, triton.cdiv(seq_l, block_l))](
            q, partial_kv, partial_ksum, out,
            q.stride(0), q.stride(1), q.stride(2),
            heads, seq_l, float(eps),
            NUM_SPLITS=num_splits, D=d, V=v_dim, BLOCK_L=block_l, BLOCK_D=block_d, BLOCK_V=block_v,
            BF16_DOT=bf16_dot, num_warps=4,
        )
        return out

    kv = torch.empty((n * heads, block_d, block_v), device=device, dtype=torch.float32)
    k_sum = torch.empty((n * heads, block_d), device=device, dtype=torch.float32)
    _linear_attn_reduce_kernel[(n * heads,)](
        partial_kv, partial_ksum, kv, k_sum,
        num_splits, BLOCK_D=block_d, BLOCK_V=block_v, num_warps=4,
    )
    _linear_attn_q_kernel[(n * heads, triton.cdiv(seq_l, block_l))](
        q, kv, k_sum, out,
        q.stride(0), q.stride(1), q.stride(2),
        heads, seq_l, float(eps),
        D=d, V=v_dim, BLOCK_L=block_l, BLOCK_D=block_d, BLOCK_V=block_v,
        BF16_DOT=bf16_dot, num_warps=4,
    )
    return out


def _elu_linear_attn_eligible(
    q: Tensor, k: Tensor, v: Tensor, eps: float = 1e-6, gemm_dtype: torch.dtype | None = None
) -> bool:
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        return False  # forward-only kernel
    return (
        q.ndim == k.ndim == v.ndim == 4
        and q.shape[0] == k.shape[0] == v.shape[0]
        and q.shape[2] == k.shape[2] == v.shape[2]
        and k.shape[1] == v.shape[1]
        and q.shape[3] == k.shape[3]
        and q.dtype in _FLOATS
        and k.dtype in _FLOATS
        and v.dtype in _FLOATS
        and gemm_dtype in (None, torch.bfloat16)
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and 0 < q.shape[3] <= 64
        and 0 < v.shape[3] <= 64
    )


ops.elu_linear_attention.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_elu_linear_attn_eligible
)(elu_linear_attention)
