"""Triton normalization kernels: fused InstanceNorm2d + PReLU (DISK), RGB-mean + InstanceNorm2d (+ unfold, XFeat),
and multi-row LayerNorm fused with residual add, left-concatenation, or window positional encoding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from flashim import ops
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature

# -- InstanceNorm2d + PReLU (one program per channel plane, either input layout) -----------------------
#
# Short rows (``S <= _IN_ROW_MAX``) run as one program per ``(b, c)`` plane that reduces the row in
# block-reduce registers and normalizes + PReLU in the same program: one read and one write when the row fits
# in one block (``S <= BLOCK``), otherwise a re-read of the row from L2 for the apply sweep. Longer rows are
# starved of programs that way, so they split each plane over ``_IN_SPLIT_BLOCK``-element slices: a stats
# kernel writes per-slice ``(sum, sumsq)`` partials and an apply kernel block-reduces the ``NSP`` partials of
# its plane in registers.
# A single channel's row is strided in NHWC, which only pays off while the whole plane is in L2, so long NHWC
# planes keep the per-pixel tile kernels (coalesced channel vectors) instead.


@triton.jit
def _in_prelu_row_kernel(
    x_ptr, w_ptr, out_ptr, C, S, eps,
    BLOCK: tl.constexpr, SINGLE: tl.constexpr, IN_NHWC: tl.constexpr, OUT_NHWC: tl.constexpr,
):
    """Program ``bc = b * C + c`` reduces its whole plane in block-reduce registers, then normalizes + PReLU.

    ``SINGLE`` (``S <= BLOCK``) keeps the row in registers; otherwise the row is looped over and re-read for
    each of the stats / apply sweeps (L2-resident).
    """
    bc = tl.program_id(0)
    c = bc % C
    b = bc // C
    xs: tl.constexpr = C if IN_NHWC else 1
    os_: tl.constexpr = C if OUT_NHWC else 1
    x_base = x_ptr + bc.to(tl.int64) * S if not IN_NHWC else x_ptr + (b.to(tl.int64) * S * C + c)
    out_base = out_ptr + bc.to(tl.int64) * S if not OUT_NHWC else out_ptr + (b.to(tl.int64) * S * C + c)
    n = tl.maximum(S.to(tl.float32), 1.0)

    if SINGLE:
        idx = tl.arange(0, BLOCK)
        mask = idx < S
        val = tl.load(x_base + idx * xs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(val, axis=0) / n
        diff = tl.where(mask, val - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / n
    else:
        acc = 0.0
        acc2 = 0.0
        for off in range(0, S, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            val = tl.load(x_base + idx * xs, mask=idx < S, other=0.0).to(tl.float32)
            acc += tl.sum(val, axis=0)
            acc2 += tl.sum(val * val, axis=0)
        mean = acc / n
        var = acc2 / n - mean * mean

    # Inductor passes Python float scalars as fp64; cast to fp32 so sqrt_rn/div_rn stay fp32 under torch.compile.
    inv_std = tl.math.div_rn(1.0, tl.math.sqrt_rn(tl.maximum(var, 0.0) + tl.cast(eps, tl.float32)))
    w = tl.load(w_ptr + c).to(tl.float32)

    if SINGLE:
        # Match unfused nn.InstanceNorm2d -> nn.PReLU intermediate rounding (no-op for FP32).
        y = ((val - mean) * inv_std).to(out_ptr.dtype.element_ty).to(tl.float32)
        y = tl.where(y > 0.0, y, y * w)
        tl.store(out_base + idx * os_, y.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        for off in range(0, S, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            mask = idx < S
            val = tl.load(x_base + idx * xs, mask=mask, other=0.0).to(tl.float32)
            y = ((val - mean) * inv_std).to(out_ptr.dtype.element_ty).to(tl.float32)
            y = tl.where(y > 0.0, y, y * w)
            tl.store(out_base + idx * os_, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _in_row_stats_kernel(x_ptr, part_ptr, C, S, BLOCK: tl.constexpr, NSP: tl.constexpr,
                         IN_NHWC: tl.constexpr):
    """Program ``(bc, k)`` writes the ``(sum, sumsq)`` of slice ``k`` of plane ``bc``; slices past ``S`` write 0."""
    pid = tl.program_id(0)
    bc = pid // NSP
    start = (pid % NSP) * BLOCK
    end = tl.minimum(start + BLOCK, S)
    xs: tl.constexpr = C if IN_NHWC else 1
    base = x_ptr + bc.to(tl.int64) * S if not IN_NHWC else x_ptr + ((bc // C).to(tl.int64) * S * C + bc % C)
    idx = start + tl.arange(0, BLOCK)
    val = tl.load(base + idx * xs, mask=idx < end, other=0.0).to(tl.float32)
    slot = bc * NSP * 2 + pid % NSP
    tl.store(part_ptr + slot, tl.sum(val, axis=0))
    tl.store(part_ptr + slot + NSP, tl.sum(val * val, axis=0))


@triton.jit
def _in_row_apply_kernel(x_ptr, w_ptr, part_ptr, out_ptr, C, S, eps,
                         BLOCK: tl.constexpr, NSP: tl.constexpr,
                         IN_NHWC: tl.constexpr, OUT_NHWC: tl.constexpr):
    """Normalizes + PReLU slice ``k`` of plane ``bc`` after block-reducing its ``NSP`` stat partials."""
    pid = tl.program_id(0)
    bc = pid // NSP
    c = bc % C
    slots = bc * NSP * 2 + tl.arange(0, NSP)
    n = tl.maximum(S.to(tl.float32), 1.0)
    mean = tl.sum(tl.load(part_ptr + slots), axis=0) / n
    var = tl.sum(tl.load(part_ptr + slots + NSP), axis=0) / n - mean * mean
    # Inductor passes Python float scalars as fp64; cast to fp32 so sqrt_rn/div_rn stay fp32 under torch.compile.
    inv_std = tl.math.div_rn(1.0, tl.math.sqrt_rn(tl.maximum(var, 0.0) + tl.cast(eps, tl.float32)))
    w = tl.load(w_ptr + c).to(tl.float32)

    start = (pid % NSP) * BLOCK
    end = tl.minimum(start + BLOCK, S)
    xs: tl.constexpr = C if IN_NHWC else 1
    os_: tl.constexpr = C if OUT_NHWC else 1
    x_base = x_ptr + bc.to(tl.int64) * S if not IN_NHWC else x_ptr + ((bc // C).to(tl.int64) * S * C + c)
    out_base = out_ptr + bc.to(tl.int64) * S if not OUT_NHWC else out_ptr + ((bc // C).to(tl.int64) * S * C + c)
    idx = start + tl.arange(0, BLOCK)
    mask = idx < end
    val = tl.load(x_base + idx * xs, mask=mask, other=0.0).to(tl.float32)
    # Match unfused nn.InstanceNorm2d -> nn.PReLU intermediate rounding (no-op for FP32).
    y = ((val - mean) * inv_std).to(out_ptr.dtype.element_ty).to(tl.float32)
    y = tl.where(y > 0.0, y, y * w)
    tl.store(out_base + idx * os_, y.to(out_ptr.dtype.element_ty), mask=mask)


# -- InstanceNorm2d + PReLU (pixel tiles): one program per ``(pixel chunk, b)`` over all channels -----------
#
# A single channel's row is a strided gather in NHWC and an NHWC store is a scatter from a row, so tiles keep
# whichever axis is contiguous innermost and transpose once when input and output layouts differ.


@triton.jit
def _in_tile_stats_kernel(
    x_ptr, sum_ptr, sq_ptr, C, S,
    BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr, IN_NHWC: tl.constexpr, G: tl.constexpr,
):
    """Program ``(g, b)`` writes the per-channel ``(sum, sumsq)`` of pixel chunk ``g``.

    Accumulates in 2D FP32 registers and reduces once after the loop to avoid per-iteration block reductions."""
    g = tl.program_id(0)
    b = tl.program_id(1)
    chunk = tl.cdiv(S, G)
    start = g * chunk
    end = tl.minimum(start + chunk, S)
    cs = tl.arange(0, BLOCK_C)
    c_mask = cs < C

    if IN_NHWC:  # tile ``[BLOCK_P, BLOCK_C]``: channels are contiguous
        acc2d = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32)
        acc_sq2d = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32)
        for off in range(start, end, BLOCK_P):
            ps = off + tl.arange(0, BLOCK_P)
            p_mask = ps < end
            val = tl.load(x_ptr + (b.to(tl.int64) * S + ps[:, None].to(tl.int64)) * C + cs[None, :],
                          mask=p_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            acc2d += val
            acc_sq2d += val * val
        acc = tl.sum(acc2d, axis=0)
        acc_sq = tl.sum(acc_sq2d, axis=0)
    else:  # tile ``[BLOCK_C, BLOCK_P]``: pixels are contiguous
        acc2d = tl.zeros((BLOCK_C, BLOCK_P), dtype=tl.float32)
        acc_sq2d = tl.zeros((BLOCK_C, BLOCK_P), dtype=tl.float32)
        for off in range(start, end, BLOCK_P):
            ps = off + tl.arange(0, BLOCK_P)
            p_mask = ps < end
            val = tl.load(x_ptr + (b.to(tl.int64) * C + cs[:, None].to(tl.int64)) * S + ps[None, :],
                          mask=c_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
            acc2d += val
            acc_sq2d += val * val
        acc = tl.sum(acc2d, axis=1)
        acc_sq = tl.sum(acc_sq2d, axis=1)

    slot = (b * G + g) * C + cs
    tl.store(sum_ptr + slot, acc, mask=c_mask)
    tl.store(sq_ptr + slot, acc_sq, mask=c_mask)


@triton.jit
def _in_tile_reduce_kernel(
    sum_ptr, sq_ptr, mean_ptr, inv_std_ptr, C, S, eps,
    G: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """Reduces ``G`` per-chunk stat partials once per batch element into ``(mean, inv_std)``."""
    b = tl.program_id(0)
    cs = tl.arange(0, BLOCK_C)
    c_mask = cs < C
    gs = tl.arange(0, G)
    slots = (b * G + gs[:, None]) * C + cs[None, :]
    n = tl.maximum(S.to(tl.float32), 1.0)
    mean = tl.sum(tl.load(sum_ptr + slots, mask=c_mask[None, :], other=0.0), axis=0) / n
    var = tl.sum(tl.load(sq_ptr + slots, mask=c_mask[None, :], other=0.0), axis=0) / n - mean * mean
    # Inductor passes Python float scalars as fp64; cast to fp32 so sqrt_rn/div_rn stay fp32 under torch.compile.
    inv_std = tl.math.div_rn(1.0, tl.math.sqrt_rn(tl.maximum(var, 0.0) + tl.cast(eps, tl.float32)))
    tl.store(mean_ptr + b * C + cs, mean, mask=c_mask)
    tl.store(inv_std_ptr + b * C + cs, inv_std, mask=c_mask)


@triton.jit
def _in_tile_apply_kernel(
    x_ptr, w_ptr, mean_ptr, inv_std_ptr, out_ptr, C, S,
    BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr,
    IN_NHWC: tl.constexpr, OUT_NHWC: tl.constexpr,
):
    """Normalizes + PReLU one pixel tile using the pre-reduced per-channel ``(mean, inv_std)``."""
    pid_p = tl.program_id(0)
    b = tl.program_id(1)
    cs = tl.arange(0, BLOCK_C)
    c_mask = cs < C

    mean = tl.load(mean_ptr + b * C + cs, mask=c_mask, other=0.0)
    inv_std = tl.load(inv_std_ptr + b * C + cs, mask=c_mask, other=0.0)
    w = tl.load(w_ptr + cs, mask=c_mask, other=0.0).to(tl.float32)

    ps = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = ps < S
    if IN_NHWC:
        val = tl.load(x_ptr + (b.to(tl.int64) * S + ps[:, None].to(tl.int64)) * C + cs[None, :],
                      mask=p_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
    else:
        val = tl.load(x_ptr + (b.to(tl.int64) * C + cs[:, None].to(tl.int64)) * S + ps[None, :],
                      mask=c_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
    # Match unfused nn.InstanceNorm2d -> nn.PReLU intermediate rounding (no-op for FP32).
    if IN_NHWC:
        y = ((val - mean[None, :]) * inv_std[None, :]).to(out_ptr.dtype.element_ty).to(tl.float32)
        y = tl.where(y > 0.0, y, y * w[None, :])
    else:
        y = ((val - mean[:, None]) * inv_std[:, None]).to(out_ptr.dtype.element_ty).to(tl.float32)
        y = tl.where(y > 0.0, y, y * w[:, None])
    if IN_NHWC == OUT_NHWC:
        if IN_NHWC:
            out_off = (b.to(tl.int64) * S + ps[:, None].to(tl.int64)) * C + cs[None, :]
            ok = p_mask[:, None] & c_mask[None, :]
        else:
            out_off = (b.to(tl.int64) * C + cs[:, None].to(tl.int64)) * S + ps[None, :]
            ok = c_mask[:, None] & p_mask[None, :]
    elif OUT_NHWC:  # [BLOCK_C, BLOCK_P] -> [BLOCK_P, BLOCK_C]
        y = tl.trans(y)
        out_off = (b.to(tl.int64) * S + ps[:, None].to(tl.int64)) * C + cs[None, :]
        ok = p_mask[:, None] & c_mask[None, :]
    else:  # [BLOCK_P, BLOCK_C] -> [BLOCK_C, BLOCK_P]
        y = tl.trans(y)
        out_off = (b.to(tl.int64) * C + cs[:, None].to(tl.int64)) * S + ps[None, :]
        ok = c_mask[:, None] & p_mask[None, :]
    tl.store(out_ptr + out_off, y.to(out_ptr.dtype.element_ty), mask=ok)


_IN_REG_MAX = 4096  # rows this short stay resident in registers for the whole program
_IN_ROW_MAX = 1 << 15  # above this row length one program per plane starves the SMs
_IN_SPLIT_BLOCK = 1 << 14  # elements per split slice


def _instance_norm_prelu_triton(
    x: Tensor, weight: Tensor, eps: float = 1e-5, *, out_channels_last: bool | None = None
) -> Tensor:
    b, c, h, w = x.shape
    s = h * w
    is_nhwc = x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous()
    if not is_nhwc:
        x = x.contiguous()
    out_nhwc = is_nhwc if out_channels_last is None else out_channels_last
    fmt = torch.channels_last if out_nhwc else torch.contiguous_format
    out = torch.empty(b, c, h, w, device=x.device, dtype=x.dtype, memory_format=fmt)
    bc = b * c
    w_contig = weight.contiguous()

    # A single channel's row is a strided gather in NHWC, and an NHWC store is a scatter from a row: tiles pay
    # off for NHWC output and for long NHWC planes, while a short NCHW plane stays cheapest in one program and
    # long NCHW planes in the split below.
    if c <= 256 and (out_nhwc != is_nhwc or (s > _IN_ROW_MAX and (out_nhwc or is_nhwc))):
        # Measured on H800 (sm_90): 2D register accumulation + separate reduce + G=256 (512 for narrow C<=32)
        # gives 3.3-7.3x over G=64 with per-iteration tl.sum (1405 -> 216 us on 1x80x896x1200 NHWC).
        block_c = max(16, triton.next_power_of_2(c))
        if block_c <= 32 and s >= 512 * 128:
            block_p_stats, block_p_out, g_max = 128, 128, 512
        elif block_c <= 128:
            block_p_stats, block_p_out, g_max = 64, 64, 256
        else:
            block_p_stats, block_p_out, g_max = 32, 32, 256
        if not out_nhwc and is_nhwc and block_p_out > 64:
            block_p_out = 64
        g = triton.next_power_of_2(min(triton.cdiv(s, block_p_stats), g_max))
        nw = 8 if block_p_stats * block_c >= 4096 else 4
        psum = torch.empty(b, g, c, device=x.device, dtype=torch.float32)
        psq = torch.empty(b, g, c, device=x.device, dtype=torch.float32)
        mean = torch.empty(b, c, device=x.device, dtype=torch.float32)
        inv_std = torch.empty(b, c, device=x.device, dtype=torch.float32)
        _in_tile_stats_kernel[(g, b)](
            x, psum, psq, c, s,
            BLOCK_P=block_p_stats, BLOCK_C=block_c, IN_NHWC=is_nhwc, G=g, num_warps=nw,
        )
        _in_tile_reduce_kernel[(b,)](
            psum, psq, mean, inv_std, c, s, eps, G=g, BLOCK_C=block_c, num_warps=4,
        )
        _in_tile_apply_kernel[(triton.cdiv(s, block_p_out), b)](
            x, w_contig, mean, inv_std, out, c, s,
            BLOCK_P=block_p_out, BLOCK_C=block_c, IN_NHWC=is_nhwc, OUT_NHWC=out_nhwc, num_warps=nw,
        )
        return out

    if s <= _IN_ROW_MAX:
        single = s <= _IN_REG_MAX
        block = triton.next_power_of_2(s) if single else _IN_ROW_MAX // 4
        _in_prelu_row_kernel[(bc,)](
            x, w_contig, out, c, s, eps,
            BLOCK=block, SINGLE=single, IN_NHWC=is_nhwc, OUT_NHWC=out_nhwc,
            num_warps=min(16, max(1, block // 512)),
        )
        return out

    nsp = triton.next_power_of_2(triton.cdiv(s, _IN_SPLIT_BLOCK))
    part = torch.empty(bc * nsp * 2, device=x.device, dtype=torch.float32)
    _in_row_stats_kernel[(bc * nsp,)](
        x, part, c, s, BLOCK=_IN_SPLIT_BLOCK, NSP=nsp, IN_NHWC=is_nhwc, num_warps=8,
    )
    _in_row_apply_kernel[(bc * nsp,)](
        x, w_contig, part, out, c, s, eps,
        BLOCK=_IN_SPLIT_BLOCK, NSP=nsp, IN_NHWC=is_nhwc, OUT_NHWC=out_nhwc, num_warps=8,
    )
    return out


def _in_prelu_eligible(x: Tensor, weight: Tensor, eps: float = 1e-5, *, out_channels_last: bool | None = None) -> bool:
    return (
        x.is_cuda and x.ndim == 4 and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and weight.ndim == 1 and weight.shape[0] == x.shape[1] and x.shape[2] * x.shape[3] > 0
    )


ops.instance_norm_prelu.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_in_prelu_eligible
)(_instance_norm_prelu_triton)


# -- RGB-mean + 1-ch InstanceNorm2d (+ optional pixel_unshuffle) for XFeat ----------------------------


@triton.jit
def _rgb_in_stats_kernel(
    img_ptr, cnt_ptr, mean_ptr, m2_ptr, S, G, s_b, s_c,
    BLOCK: tl.constexpr,
):
    """Pass 1: reads contiguous NCHW ``[B, 3, H, W]``, averages RGB on the fly, accumulates chunk Welford stats."""
    g = tl.program_id(0)
    b = tl.program_id(1)
    chunk = tl.cdiv(S, G)
    start = g * chunk
    end = tl.minimum(start + chunk, S)
    base = img_ptr + b.to(tl.int64) * s_b
    inv3 = 1.0 / 3.0

    count = 0.0
    mean = 0.0
    m2 = 0.0
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < end
        r = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(base + s_c + idx, mask=mask, other=0.0).to(tl.float32)
        bv = tl.load(base + 2 * s_c + idx, mask=mask, other=0.0).to(tl.float32)
        val = (r + gv + bv) * inv3
        bn = tl.sum(mask.to(tl.float32), axis=0)
        bm = tl.sum(val, axis=0) / tl.maximum(bn, 1.0)
        diff = tl.where(mask, val - bm, 0.0)
        bm2 = tl.sum(diff * diff, axis=0)
        new_count = count + bn
        delta = bm - mean
        mean = tl.where(new_count > 0.0, mean + delta * (bn / tl.maximum(new_count, 1.0)), 0.0)
        m2 = m2 + bm2 + delta * delta * (count * bn / tl.maximum(new_count, 1.0))
        count = new_count

    slot = b * G + g
    tl.store(cnt_ptr + slot, count)
    tl.store(mean_ptr + slot, mean)
    tl.store(m2_ptr + slot, m2)


@triton.jit
def _rgb_in_apply_kernel(
    img_ptr, cnt_ptr, mean_ptr, m2_ptr, gray_ptr, unfold_ptr,
    H, W, eps, s_b, s_c,
    G: tl.constexpr, BLOCK: tl.constexpr, UNFOLD: tl.constexpr,
):
    """Pass 2: merges ``G`` stats, normalizes RGB mean, writes ``gray`` ``[B, 1, H, W]`` and (when ``UNFOLD > 0``)
    ``pixel_unshuffle(gray, UNFOLD)`` ``[B, UNFOLD^2, H//UNFOLD, W//UNFOLD]`` in one pass."""
    pid_s = tl.program_id(0)
    b = tl.program_id(1)
    S = H * W

    gs = tl.arange(0, G)
    slot = b * G + gs
    cnt = tl.load(cnt_ptr + slot)
    m = tl.load(mean_ptr + slot)
    m2 = tl.load(m2_ptr + slot)
    total = tl.sum(cnt, axis=0)
    mean = tl.sum(cnt * m, axis=0) / tl.maximum(total, 1.0)
    dm = m - mean
    var = tl.sum(m2 + cnt * dm * dm, axis=0) / tl.maximum(total, 1.0)
    # Inductor passes Python float scalars as fp64; cast to fp32 so sqrt_rn/div_rn stay fp32 under torch.compile.
    inv_std = tl.math.div_rn(1.0, tl.math.sqrt_rn(var + tl.cast(eps, tl.float32)))
    inv3 = 1.0 / 3.0

    idx = pid_s * BLOCK + tl.arange(0, BLOCK)
    mask = idx < S
    base = img_ptr + b.to(tl.int64) * s_b
    r = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(base + s_c + idx, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(base + 2 * s_c + idx, mask=mask, other=0.0).to(tl.float32)
    y = ((r + gv + bv) * inv3 - mean) * inv_std
    y_out = y.to(gray_ptr.dtype.element_ty)
    tl.store(gray_ptr + b.to(tl.int64) * S + idx, y_out, mask=mask)

    if UNFOLD > 0:
        row = idx // W
        col = idx % W
        uh = H // UNFOLD
        uw = W // UNFOLD
        ch = (row % UNFOLD) * UNFOLD + (col % UNFOLD)
        uy = row // UNFOLD
        ux = col // UNFOLD
        u_off = ((b.to(tl.int64) * (UNFOLD * UNFOLD) + ch) * uh + uy) * uw + ux
        tl.store(unfold_ptr + u_off, y_out, mask=mask)


def _pick_chunks(spatial: int, max_chunks: int = 32) -> int:
    g = 1
    while g < max_chunks and spatial >= g * 8192:
        g *= 2
    return g


def _rgb_mean_instance_norm_triton(
    image: Tensor, eps: float = 1e-5, *, dtype: torch.dtype | None = None, unfold: int = 0
) -> Tensor | tuple[Tensor, Tensor]:
    img = image.contiguous()
    b, _, h, w = img.shape
    s = h * w
    out_dtype = img.dtype if dtype is None else dtype
    g = _pick_chunks(s, max_chunks=64)
    cnt = torch.empty(b, g, device=img.device, dtype=torch.float32)
    mean = torch.empty(b, g, device=img.device, dtype=torch.float32)
    m2 = torch.empty(b, g, device=img.device, dtype=torch.float32)
    _rgb_in_stats_kernel[(g, b)](img, cnt, mean, m2, s, g, img.stride(0), img.stride(1), BLOCK=1024, num_warps=4)
    gray = torch.empty(b, 1, h, w, device=img.device, dtype=out_dtype)
    unfolded = (
        torch.empty(b, unfold * unfold, h // unfold, w // unfold, device=img.device, dtype=out_dtype)
        if unfold > 0 else gray
    )
    block = 1024
    _rgb_in_apply_kernel[(triton.cdiv(s, block), b)](
        img, cnt, mean, m2, gray, unfolded, h, w, eps, img.stride(0), img.stride(1),
        G=g, BLOCK=block, UNFOLD=unfold, num_warps=4,
    )
    return (gray, unfolded) if unfold > 0 else gray


def _rgb_in_eligible(image: Tensor, eps: float = 1e-5, *, dtype: torch.dtype | None = None, unfold: int = 0) -> bool:
    if not (image.is_cuda and image.ndim == 4 and image.shape[1] == 3 and image.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return False
    if unfold > 0 and (image.shape[2] % unfold != 0 or image.shape[3] % unfold != 0):
        return False
    return image.shape[2] * image.shape[3] > 0


ops.rgb_mean_instance_norm.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_rgb_in_eligible
)(_rgb_mean_instance_norm_triton)


@triton.jit
def _residual_layernorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    rows,
    eps,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.arange(0, BLOCK_N)
    row_ok = row < rows
    col_ok = col < C
    mask = row_ok[:, None] & col_ok[None, :]
    offs = row[:, None] * C + col[None, :]

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) / C
    diff = tl.where(col_ok[None, :], x - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) / C
    rstd = tl.rsqrt(var + tl.cast(eps, tl.float32))
    w = tl.load(w_ptr + col, mask=col_ok, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + col, mask=col_ok, other=0.0).to(tl.float32)
    y = (diff * rstd[:, None]) * w[None, :] + b[None, :]
    y = y.to(out_ptr.dtype.element_ty)
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + offs, mask=mask, other=0.0)
        y = (res.to(tl.float32) + y.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _cat_layernorm_kernel(
    left_ptr,
    right_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    rows,
    eps,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.arange(0, BLOCK_N)
    row_ok = row < rows
    col_ok = col < C
    mask = row_ok[:, None] & col_ok[None, :]
    in_offs = row[:, None] * C + col[None, :]
    out_base = row[:, None] * (2 * C) + col[None, :]

    left = tl.load(left_ptr + in_offs, mask=mask, other=0.0)
    tl.store(out_ptr + out_base, left, mask=mask)

    r = tl.load(right_ptr + in_offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(r, axis=1) / C
    diff = tl.where(col_ok[None, :], r - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) / C
    rstd = tl.rsqrt(var + tl.cast(eps, tl.float32))
    w = tl.load(w_ptr + col, mask=col_ok, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + col, mask=col_ok, other=0.0).to(tl.float32)
    y = ((diff * rstd[:, None]) * w[None, :] + b[None, :]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + out_base + C, y, mask=mask)


def residual_layernorm(
    x: Tensor, residual: Tensor | None, weight: Tensor, bias: Tensor, eps: float = 1e-5
) -> Tensor:
    c = x.shape[-1]
    rows = x.numel() // c
    if rows == 0:
        return torch.empty_like(x)
    x_c = x.contiguous()
    res_c = x_c if residual is None else residual.contiguous()
    out = torch.empty_like(x_c)
    block_n = triton.next_power_of_2(c)
    block_m = 8 if block_n <= 256 else 4
    _residual_layernorm_kernel[(triton.cdiv(rows, block_m),)](
        x_c,
        res_c,
        weight,
        bias,
        out,
        rows,
        eps,
        C=c,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HAS_RESIDUAL=residual is not None,
        num_warps=4,
    )
    return out


def cat_layernorm(left: Tensor, right: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    c = right.shape[-1]
    rows = right.numel() // c
    out_shape = (*right.shape[:-1], 2 * c)
    if rows == 0:
        return right.new_empty(out_shape)
    left_c = left.contiguous()
    right_c = right.contiguous()
    out = right.new_empty(out_shape)
    block_n = triton.next_power_of_2(c)
    block_m = 8 if block_n <= 256 else 4
    _cat_layernorm_kernel[(triton.cdiv(rows, block_m),)](
        left_c,
        right_c,
        weight,
        bias,
        out,
        rows,
        eps,
        C=c,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


def _residual_ln_eligible(
    x: Tensor, residual: Tensor | None, weight: Tensor, bias: Tensor, eps: float = 1e-5
) -> bool:
    if torch.is_grad_enabled() or x.dtype not in _FLOATS or x.shape[-1] > 1024:
        return False
    if weight.dtype != x.dtype or bias.dtype != x.dtype:
        return False
    return residual is None or (residual.shape == x.shape and residual.dtype == x.dtype)


def _cat_ln_eligible(left: Tensor, right: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> bool:
    return (
        not torch.is_grad_enabled()
        and right.dtype in _FLOATS
        and left.shape == right.shape
        and left.dtype == right.dtype
        and weight.dtype == right.dtype
        and bias.dtype == right.dtype
        and right.shape[-1] <= 1024
    )


ops.residual_layernorm.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_residual_ln_eligible
)(residual_layernorm)
ops.cat_layernorm.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_cat_ln_eligible
)(cat_layernorm)


@triton.jit
def _pos_cat_layernorm_kernel(
    x_ptr,
    x_pre_ptr,
    pos_ptr,
    pos_pre_ptr,
    w_ptr,
    b_ptr,
    out_pos_ptr,
    out_norm_ptr,
    B,
    n_first_blocks,
    eps,
    L0: tl.constexpr,
    L1: tl.constexpr,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_POS_PRE: tl.constexpr,
    RETURN_ALL_POS: tl.constexpr,
):
    """Split-grid fused positional add + sequence concat + LayerNorm.

    Programs ``0 .. n_first_blocks - 1`` process ``x`` (``B * L0`` rows) and programs ``n_first_blocks ..`` process
    ``x_pre`` (``B * L1`` rows), giving 100% coalesced reads and zero branch divergence."""
    pid = tl.program_id(0)
    col = tl.arange(0, BLOCK_N)
    col_ok = col < C
    L_TOT: tl.constexpr = L0 + L1
    w = tl.load(w_ptr + col, mask=col_ok, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + col, mask=col_ok, other=0.0).to(tl.float32)

    if pid < n_first_blocks:
        row = pid.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = row < (B.to(tl.int64) * L0)
        mask = row_ok[:, None] & col_ok[None, :]
        b_idx = row // L0
        l_idx = row - b_idx * L0
        vx = tl.load(x_ptr + row[:, None] * C + col[None, :], mask=mask, other=0.0)
        vp = tl.load(pos_ptr + l_idx[:, None] * C + col[None, :], mask=mask, other=0.0)
        val = (vx.to(tl.float32) + vp.to(tl.float32)).to(out_norm_ptr.dtype.element_ty)
        norm_row = b_idx * L_TOT + l_idx
        if RETURN_ALL_POS:
            tl.store(out_pos_ptr + norm_row[:, None] * C + col[None, :], val, mask=mask)
        else:
            tl.store(out_pos_ptr + row[:, None] * C + col[None, :], val, mask=mask)
    else:
        row = (pid - n_first_blocks).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = row < (B.to(tl.int64) * L1)
        mask = row_ok[:, None] & col_ok[None, :]
        b_idx = row // L1
        l_idx = row - b_idx * L1
        vx = tl.load(x_pre_ptr + row[:, None] * C + col[None, :], mask=mask, other=0.0)
        if HAS_POS_PRE:
            vp = tl.load(pos_pre_ptr + l_idx[:, None] * C + col[None, :], mask=mask, other=0.0)
            val = (vx.to(tl.float32) + vp.to(tl.float32)).to(out_norm_ptr.dtype.element_ty)
        else:
            val = vx.to(out_norm_ptr.dtype.element_ty)
        norm_row = b_idx * L_TOT + L0 + l_idx
        if RETURN_ALL_POS:
            tl.store(out_pos_ptr + norm_row[:, None] * C + col[None, :], val, mask=mask)

    vf = val.to(tl.float32)
    mean = tl.sum(vf, axis=1) / C
    diff = tl.where(col_ok[None, :], vf - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) / C
    rstd = tl.rsqrt(var + tl.cast(eps, tl.float32))
    y = ((diff * rstd[:, None]) * w[None, :] + b[None, :]).to(out_norm_ptr.dtype.element_ty)
    tl.store(out_norm_ptr + norm_row[:, None] * C + col[None, :], y, mask=mask)


def pos_cat_layernorm(
    x: Tensor,
    x_pre: Tensor,
    pos: Tensor,
    pos_pre: Tensor | None,
    weight: Tensor,
    bias: Tensor,
    eps: float = 1e-5,
    *,
    return_all_pos: bool = False,
) -> tuple[Tensor, Tensor]:
    b_size, l0, c = x.shape
    l1 = x_pre.shape[1]
    l_tot = l0 + l1
    if b_size == 0:
        out_pos = x.new_empty((0, l_tot if return_all_pos else l0, c))
        return out_pos, x.new_empty((0, l_tot, c))
    x_c = x.contiguous()
    xp_c = x_pre.contiguous()
    pos_c = pos.to(x.dtype).reshape(l0, c).contiguous()
    pos_pre_c = None if pos_pre is None else pos_pre.to(x.dtype).reshape(l1, c).contiguous()
    out_pos = x.new_empty((b_size, l_tot if return_all_pos else l0, c))
    out_norm = x.new_empty((b_size, l_tot, c))
    block_n = triton.next_power_of_2(c)
    block_m = 8 if block_n <= 256 else 4
    n_first = triton.cdiv(b_size * l0, block_m)
    n_second = triton.cdiv(b_size * l1, block_m)
    _pos_cat_layernorm_kernel[(n_first + n_second,)](
        x_c,
        xp_c,
        pos_c,
        pos_pre_c if pos_pre_c is not None else pos_c,
        weight,
        bias,
        out_pos,
        out_norm,
        b_size,
        n_first,
        eps,
        L0=l0,
        L1=l1,
        C=c,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HAS_POS_PRE=pos_pre_c is not None,
        RETURN_ALL_POS=return_all_pos,
        num_warps=4,
    )
    return out_pos, out_norm


def _pos_cat_ln_eligible(
    x: Tensor,
    x_pre: Tensor,
    pos: Tensor,
    pos_pre: Tensor | None,
    weight: Tensor,
    bias: Tensor,
    eps: float = 1e-5,
    *,
    return_all_pos: bool = False,
) -> bool:
    return (
        not torch.is_grad_enabled()
        and x.ndim == 3
        and x_pre.ndim == 3
        and x.shape[0] == x_pre.shape[0]
        and x.shape[2] == x_pre.shape[2]
        and x.dtype in _FLOATS
        and x_pre.dtype == x.dtype
        and weight.dtype == x.dtype
        and bias.dtype == x.dtype
        and x.shape[2] <= 1024
        and x.shape[1] > 0
        and x_pre.shape[1] > 0
    )


ops.pos_cat_layernorm.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_pos_cat_ln_eligible
)(pos_cat_layernorm)
