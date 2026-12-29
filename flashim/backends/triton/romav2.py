"""RoMaV2-specific kernels.

Fused refiner input: projected features, warped features, displacement embedding
and local correlation, written once as the BF16 channels-last input of the first conv block.

The correlation window offsets are whole feature pixels, so every tap shares the
bilinear weights of the warp point: the kernel computes ``f_a . f_b`` at the
``(2r+2)^2`` integer corners once and blends them into the ``(2r+1)^2`` taps, instead
of gathering 4 corners per tap. The 2x2 centre corners also give ``f_ba``.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from flashim import ops
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature


@triton.jit
def _refiner_input_kernel(
    fa_ptr,
    fb_ptr,
    warp_ptr,
    emb_w_ptr,
    emb_b_ptr,
    scale_ptr,
    out_ptr,
    rows,
    corr_scale,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    E: tl.constexpr,
    EE: tl.constexpr,
    R: tl.constexpr,
    KK: tl.constexpr,
    HAS_CORR: tl.constexpr,
    C_TOTAL: tl.constexpr,
    pair,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = row < rows
    pix = row % (HEIGHT * WIDTH)
    img_base = row - pix  # first pixel of this image
    if pair > 0:
        # Stacked directions: image i of the 2*pair stack pairs with image (i + pair) % (2*pair).
        img = row // (HEIGHT * WIDTH)
        img_base = ((img + pair) % (2 * pair)) * (HEIGHT * WIDTH)  # first pixel of the partner
    y = pix // WIDTH
    x = pix - y * WIDTH

    wx = tl.load(warp_ptr + row * 2, mask=valid, other=0.0)
    wy = tl.load(warp_ptr + row * 2 + 1, mask=valid, other=0.0)
    # grid_sample(align_corners=False): pixel = ((coord + 1) * size - 1) / 2
    px = ((wx + 1.0) * WIDTH - 1.0) * 0.5
    py = ((wy + 1.0) * HEIGHT - 1.0) * 0.5
    x0f = tl.floor(px)
    y0f = tl.floor(py)
    fx = px - x0f
    fy = py - y0f
    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    out_row = out_ptr + row[:, None] * C_TOTAL
    k_idx = tl.arange(0, KK)
    corr = tl.zeros((BLOCK_M, KK), dtype=tl.float32)
    SPAN: tl.constexpr = 2 * R + 2
    TAPS: tl.constexpr = 2 * R + 1

    # Chunk P by BLOCK_P (64 when P > 64, e.g. 3x64 for P=192): avoids 256-wide padding waste and
    # eliminates register spilling across fa/fba/fb (2.6-3.2x faster on sm_90; f_a and f_ba stay bit-exact).
    for p0 in range(0, P, BLOCK_P):
        ch = p0 + tl.arange(0, BLOCK_P)
        cmask = ch < P
        store_mask = valid[:, None] & cmask[None, :]
        fa = tl.load(fa_ptr + row[:, None] * P + ch[None, :], mask=store_mask, other=0.0)
        tl.store(out_row + ch[None, :], fa.to(tl.bfloat16), mask=store_mask)
        fba = tl.zeros((BLOCK_M, BLOCK_P), dtype=tl.float32)
        for v in tl.static_range(SPAN):
            cy = y0 + (v - R)
            in_y = valid & (cy >= 0) & (cy < HEIGHT)
            for u in tl.static_range(SPAN):
                cx = x0 + (u - R)
                inb = in_y & (cx >= 0) & (cx < WIDTH)
                fb = tl.load(
                    fb_ptr + (img_base + cy * WIDTH + cx)[:, None] * P + ch[None, :],
                    mask=inb[:, None] & cmask[None, :],
                    other=0.0,
                )
                if v == R:
                    if u == R:
                        fba += w00[:, None] * fb
                    if u == R + 1:
                        fba += w10[:, None] * fb
                if v == R + 1:
                    if u == R:
                        fba += w01[:, None] * fb
                    if u == R + 1:
                        fba += w11[:, None] * fb
                if HAS_CORR:
                    dot = tl.sum(fa * fb, axis=1) * corr_scale
                    # corner (u, v) feeds taps (i, j) with i in {u-1, u}, j in {v-1, v}
                    if u < TAPS and v < TAPS:
                        corr += tl.where(k_idx[None, :] == v * TAPS + u, (w00 * dot)[:, None], 0.0)
                    if u >= 1 and v < TAPS:
                        corr += tl.where(k_idx[None, :] == v * TAPS + (u - 1), (w10 * dot)[:, None], 0.0)
                    if u < TAPS and v >= 1:
                        corr += tl.where(k_idx[None, :] == (v - 1) * TAPS + u, (w01 * dot)[:, None], 0.0)
                    if u >= 1 and v >= 1:
                        corr += tl.where(k_idx[None, :] == (v - 1) * TAPS + (u - 1), (w11 * dot)[:, None], 0.0)
        tl.store(out_row + P + ch[None, :], fba.to(tl.bfloat16), mask=store_mask)

    # Displacement embedding: E outputs of a 1x1 conv over (scale * (warp - grid)).
    gx = (2.0 * x.to(tl.float32) + 1.0) / WIDTH - 1.0
    gy = (2.0 * y.to(tl.float32) + 1.0) / HEIGHT - 1.0
    dx = (wx - gx) * tl.load(scale_ptr)
    dy = (wy - gy) * tl.load(scale_ptr + 1)
    e_idx = tl.arange(0, EE)
    emask = e_idx < E
    ew0 = tl.load(emb_w_ptr + e_idx * 2, mask=emask, other=0.0)
    ew1 = tl.load(emb_w_ptr + e_idx * 2 + 1, mask=emask, other=0.0)
    eb = tl.load(emb_b_ptr + e_idx, mask=emask, other=0.0)
    emb = tl.fma(dx[:, None], ew0[None, :], tl.fma(dy[:, None], ew1[None, :], eb[None, :]))
    tl.store(out_row + 2 * P + e_idx[None, :], emb.to(tl.bfloat16), mask=valid[:, None] & emask[None, :])

    if HAS_CORR:
        tl.store(
            out_row + 2 * P + E + k_idx[None, :],
            corr.to(tl.bfloat16),
            mask=valid[:, None] & (k_idx[None, :] < TAPS * TAPS),
        )


def refiner_input(
    f_a: Tensor,
    f_b: Tensor,
    warp: Tensor,
    emb_weight: Tensor,
    emb_bias: Tensor,
    scale_factor: Tensor,
    radius: int,
    pair: int = 0,
    *,
    block_m: int | None = None,
    num_warps: int = 4,
) -> Tensor:
    batch, h, w, p = f_a.shape
    e = emb_weight.shape[0]
    has_corr = radius >= 0
    r = radius if has_corr else 0
    k = (2 * r + 1) ** 2 if has_corr else 0
    c_total = 2 * p + e + k
    rows = batch * h * w
    block_p = 64 if p > 64 else triton.next_power_of_2(p)
    if block_m is None:
        # BLOCK_P=64, BLOCK_M=16, num_warps=4 measured 2.6-3.2x faster on H800 for P=192; smaller P keeps wider M.
        block_m = 16 if p > 64 else max(16, min(128, 4096 // block_p))
    out = torch.empty((batch, h, w, c_total), device=f_a.device, dtype=torch.bfloat16)
    if emb_weight.shape != (e, 2) or emb_weight.dtype != torch.float32 or not emb_weight.is_contiguous():
        emb_weight = emb_weight.reshape(e, 2).float().contiguous()
    if emb_bias.dtype != torch.float32 or not emb_bias.is_contiguous():
        emb_bias = emb_bias.float().contiguous()
    if scale_factor.dtype != torch.float32 or not scale_factor.is_contiguous():
        scale_factor = scale_factor.float().contiguous()
    _refiner_input_kernel[(triton.cdiv(rows, block_m),)](
        f_a,
        f_b,
        warp,
        emb_weight,
        emb_bias,
        scale_factor,
        out,
        rows,
        1.0 / math.sqrt(p),
        HEIGHT=h,
        WIDTH=w,
        P=p,
        BLOCK_P=block_p,
        E=e,
        EE=triton.next_power_of_2(e),
        R=r,
        KK=triton.next_power_of_2(max(k, 1)),
        HAS_CORR=has_corr,
        C_TOTAL=c_total,
        pair=pair,
        BLOCK_M=block_m,
        num_warps=num_warps,
    )
    return out.permute(0, 3, 1, 2)


@triton.jit
def _softplus(x):
    # torch.nn.functional.softplus(beta=1, threshold=20)
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))


@triton.jit
def _refiner_heads_kernel(
    z_ptr,
    w_ptr,
    b_ptr,
    prev_warp_ptr,
    prev_conf_ptr,
    warp_ptr,
    conf_ptr,
    rows,
    inv_norm_x,
    inv_norm_y,
    C: tl.constexpr,
    PREV_CONF_C: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = row < rows
    ch = tl.arange(0, C)
    z = tl.load(z_ptr + row[:, None] * C + ch[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    # Six FP32 dot products per pixel on CUDA cores: exact FP32 (the cuDNN 1x1 conv this
    # replaces runs in TF32 under torch's default cudnn.allow_tf32) and cheaper than tl.dot
    # padding 6 outputs to 16.
    d0 = tl.sum(z * tl.load(w_ptr + 0 * C + ch)[None, :], axis=1) + tl.load(b_ptr + 0)
    d1 = tl.sum(z * tl.load(w_ptr + 1 * C + ch)[None, :], axis=1) + tl.load(b_ptr + 1)
    c0 = tl.sum(z * tl.load(w_ptr + 2 * C + ch)[None, :], axis=1) + tl.load(b_ptr + 2)
    x1 = tl.sum(z * tl.load(w_ptr + 3 * C + ch)[None, :], axis=1) + tl.load(b_ptr + 3)
    l10 = tl.sum(z * tl.load(w_ptr + 4 * C + ch)[None, :], axis=1) + tl.load(b_ptr + 4)
    x3 = tl.sum(z * tl.load(w_ptr + 5 * C + ch)[None, :], axis=1) + tl.load(b_ptr + 5)
    warp_x = tl.load(prev_warp_ptr + row * 2, mask=valid) + d0 * inv_norm_x
    warp_y = tl.load(prev_warp_ptr + row * 2 + 1, mask=valid) + d1 * inv_norm_y
    tl.store(warp_ptr + row * 2, warp_x, mask=valid)
    tl.store(warp_ptr + row * 2 + 1, warp_y, mask=valid)

    l00 = _softplus(x1) + 1e-6
    l11 = _softplus(x3) + 1e-6
    p0 = tl.load(prev_conf_ptr + row * PREV_CONF_C, mask=valid)
    tl.store(conf_ptr + row * 4, p0 + c0, mask=valid)
    if PREV_CONF_C == 4:
        tl.store(conf_ptr + row * 4 + 1, tl.load(prev_conf_ptr + row * 4 + 1, mask=valid) + l00 * l00, mask=valid)
        tl.store(conf_ptr + row * 4 + 2, tl.load(prev_conf_ptr + row * 4 + 2, mask=valid) + l00 * l10, mask=valid)
        tl.store(
            conf_ptr + row * 4 + 3,
            tl.load(prev_conf_ptr + row * 4 + 3, mask=valid) + (l10 * l10 + l11 * l11),
            mask=valid,
        )
    else:
        tl.store(conf_ptr + row * 4 + 1, l00 * l00, mask=valid)
        tl.store(conf_ptr + row * 4 + 2, l00 * l10, mask=valid)
        tl.store(conf_ptr + row * 4 + 3, l10 * l10 + l11 * l11, mask=valid)


def refiner_heads(
    z: Tensor,
    weight: Tensor,
    bias: Tensor,
    prev_warp: Tensor,
    prev_confidence: Tensor,
    refine_init: float,
    *,
    block_m: int | None = None,
    num_warps: int = 4,
) -> tuple[Tensor, Tensor]:
    batch, channels, h, w = z.shape
    rows = batch * h * w
    if block_m is None:
        block_m = max(16, min(128, 8192 // channels))
    prev_warp = prev_warp.float().contiguous()
    prev_confidence = prev_confidence.float().contiguous()
    warp = torch.empty((batch, h, w, 2), device=z.device, dtype=torch.float32)
    confidence = torch.empty((batch, h, w, 4), device=z.device, dtype=torch.float32)
    if weight.dtype != torch.float32 or not weight.is_contiguous():
        weight = weight.float().contiguous()
    if bias.dtype != torch.float32 or not bias.is_contiguous():
        bias = bias.float().contiguous()
    _refiner_heads_kernel[(triton.cdiv(rows, block_m),)](
        z,
        weight,
        bias,
        prev_warp,
        prev_confidence,
        warp,
        confidence,
        rows,
        1.0 / (refine_init * w),
        1.0 / (refine_init * h),
        C=channels,
        PREV_CONF_C=prev_confidence.shape[-1],
        BLOCK_M=block_m,
        num_warps=num_warps,
    )
    return warp, confidence

# -- registrations ---------------------------------------------------------------------------------------

def _refiner_input_eligible(f_a, f_b, warp, emb_weight, emb_bias, scale_factor, radius, pair=0) -> bool:
    return (
        f_a.dtype == f_b.dtype == warp.dtype == torch.float32
        and f_a.is_contiguous()
        and f_b.is_contiguous()
        and warp.is_contiguous()
        and f_a.shape == f_b.shape
        and f_a.shape[-1] <= 256
        and emb_weight.shape[0] <= 128
        and radius <= 3
        and f_a.numel() * 4 < 2**31
    )


@ops.romav2_refiner_input.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_refiner_input_eligible
)
def _refiner_input_impl(f_a, f_b, warp, emb_weight, emb_bias, scale_factor, radius, pair=0):
    return refiner_input(f_a, f_a if pair > 0 else f_b, warp, emb_weight, emb_bias, scale_factor, radius, pair)


def _refiner_heads_eligible(z, weight, bias, prev_warp, prev_confidence, refine_init) -> bool:
    return (
        z.ndim == 4
        and z.dtype == torch.bfloat16
        and z.is_contiguous(memory_format=torch.channels_last)
        and z.shape[1] in (32, 64, 128, 256, 512)
        and tuple(weight.shape) == (6, z.shape[1])
        and prev_confidence.shape[-1] in (1, 4)
        and z.numel() < 2**31
    )


ops.romav2_refiner_heads.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_refiner_heads_eligible
)(refiner_heads)
