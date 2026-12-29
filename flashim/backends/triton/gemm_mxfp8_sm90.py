"""Hopper (``sm_90``) MXFP8 GEMMs via lossless E4M3+E8M0 -> BF16 dequantization and cuBLAS BF16 Tensor Cores.

Hopper has FP8 WGMMA (1,979 TFLOPS) but no native block-32 scaled MMA (Blackwell ``sm_100+`` only). Emulating
block-32 scaling with per-block FP32 promotion in Triton (``_fp8_gemm_kernel``, ``_mxfp8_scaled_mm_kernel``) stalls
behind WGMMA/FFMA serialization and caps out at ~160-280 TFLOPS on ``mxfp8_linear`` and ~76-123 TFLOPS on
``mxfp8_scaled_mm`` on an H800 SXM5. Even a warp-specialized CUDA C++ ``sm_90a`` TMA + FP8 WGMMA prototype reached
only ~205-261 TFLOPS.

Because E4M3 has 3 mantissa bits and E8M0 is a pure power of two, every normal MXFP8 value is exactly representable
in BF16 (7 mantissa bits, 8 exponent bits). Dequantizing to BF16 at HBM3 bandwidth (~2.4-2.7 TB/s with bitcast
``(exp + 127) << 23`` scale decoding) and running cuBLAS BF16 ``F.linear`` (530-730 TFLOPS on H800) gives:

- ``mxfp8_linear`` (weights pre-dequantized once in ``Op.bind`` ``prepare``): 1.35-3.38x faster across all real
  shapes (``N >= 128``), and ~12x closer to the FP32 reference (``rel ~ 1-3e-5`` vs ``4.3e-4`` for FP8 WGMMA).
- ``mxfp8_scaled_mm`` (``K > 128``): 1.76-3.64x faster across all real refiner shapes (``K in {192, 512, 576, 1152}``),
  with ``rel ~ 1e-5``. At ``K <= 128`` (e.g. ``[819200, 128] x [128, 128]``), the intermediate BF16 traffic outweighs
  the compute win so ``K <= 128`` falls through to the fused kernel.

Both dequant kernels and ``F.linear`` are natively traceable by ``torch.compile`` and CUDA-graph safe.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

from flashim import ops
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature
from flashim.quant.tensor import QuantizedTensor, QuantizedWeight


@triton.jit
def _dequant_static_e4m3_to_bf16_kernel(
    x_ptr,
    scale_exp_ptr,
    out_ptr,
    rows,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Dequantize ``[rows, K]`` E4M3 activations with static ``[K // 32]`` int8 exponents to BF16."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_m = offs_m < rows
    if EVEN_K:
        mask = mask_m[:, None]
        kb = offs_k // 32
        exp = tl.load(scale_exp_ptr + kb).to(tl.int32)
    else:
        mask_k = offs_k < K
        mask = mask_m[:, None] & mask_k[None, :]
        kb = offs_k // 32
        exp = tl.load(scale_exp_ptr + kb, mask=mask_k, other=-127).to(tl.int32)
    idx = offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    scale = ((exp + 127) << 23).to(tl.float32, bitcast=True)
    tl.store(out_ptr + idx, (x * scale[None, :]).to(tl.bfloat16), mask=mask)


def dequant_static_bf16(x_mat: Tensor, scale_exponent: Tensor) -> Tensor:
    """Dequantize contiguous ``[rows, K]`` E4M3 + static ``[K // 32]`` int8 exponents to BF16."""
    rows, k = x_mat.shape
    out = torch.empty((rows, k), device=x_mat.device, dtype=torch.bfloat16)
    if rows == 0:
        return out
    block_k = min(256, triton.next_power_of_2(k))
    block_m = 32
    grid = (triton.cdiv(rows, block_m), triton.cdiv(k, block_k))
    _dequant_static_e4m3_to_bf16_kernel[grid](
        x_mat,
        scale_exponent,
        out,
        rows,
        K=k,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        EVEN_K=(k % block_k == 0),
        num_warps=4,
    )
    return out


@triton.jit
def _dequant_swizzled_e4m3_to_bf16_kernel(
    x_ptr,
    scale_u32_ptr,
    out_ptr,
    rows,
    K: tl.constexpr,
    SCALE_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Dequantize ``[rows, K]`` E4M3 with ``SWIZZLE_32_4_4`` E8M0 scales to BF16.

    Each program processes ``[BLOCK_M, 128]`` (4 K-blocks of 32), reading all 4 E8M0 scale bytes per row in one
    coalesced ``uint32`` load (measured 2,687 GB/s at ``BLOCK_M=64, num_warps=4`` on H800).
    """
    pid_m = tl.program_id(0)
    pid_g4 = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows

    in_tile = offs_m % 128
    scale_off = ((offs_m // 128).to(tl.int64) * SCALE_TILES + pid_g4) * 128 + (in_tile % 32) * 4 + (in_tile // 32)
    pack = tl.load(scale_u32_ptr + scale_off, mask=mask_m, other=0)

    k_base = pid_g4 * 128
    if k_base + 128 <= K:
        k128 = tl.arange(0, 128)
        idx = offs_m[:, None].to(tl.int64) * K + (k_base + k128)[None, :]
        x = tl.load(x_ptr + idx, mask=mask_m[:, None], other=0.0).to(tl.float32)
        sub = k128 // 32
        s_byte = (pack[:, None] >> (sub[None, :] * 8)) & 0xFF
        s = (s_byte << 23).to(tl.float32, bitcast=True)
        tl.store(out_ptr + idx, (x * s).to(tl.bfloat16), mask=mask_m[:, None])
    else:
        k32 = tl.arange(0, 32)
        for sub in tl.static_range(4):
            kk = k_base + sub * 32
            if kk < K:
                offs_k = kk + k32
                idx = offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
                x = tl.load(x_ptr + idx, mask=mask_m[:, None], other=0.0).to(tl.float32)
                s = (((pack >> (sub * 8)) & 0xFF) << 23).to(tl.float32, bitcast=True)
                tl.store(out_ptr + idx, (x * s[:, None]).to(tl.bfloat16), mask=mask_m[:, None])


def dequant_swizzled_bf16(x: Tensor, scale: Tensor) -> Tensor:
    """Dequantize contiguous ``[rows, K]`` E4M3 + ``SWIZZLE_32_4_4`` E8M0 scales to BF16."""
    rows, k = x.shape
    out = torch.empty((rows, k), device=x.device, dtype=torch.bfloat16)
    if rows == 0:
        return out
    scale_tiles = (k // 32 + 3) // 4
    block_m = 64
    grid = (triton.cdiv(rows, block_m), scale_tiles)
    _dequant_swizzled_e4m3_to_bf16_kernel[grid](
        x,
        scale.view(torch.uint32),
        out,
        rows,
        K=k,
        SCALE_TILES=scale_tiles,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return out


# -- registrations (Hopper sm_90 only, via Feature.WGMMA) ------------------------------------------------


def _prepare_mxfp8_bf16(weight: QuantizedWeight) -> tuple[Tensor]:
    """Pre-dequantize padded ``[N, K]`` MXFP8 weights to BF16 once at ``Op.bind`` time."""
    n, k = weight.out_features, weight.in_features
    blocks = weight.values.reshape(n, k // 32, 32).float()
    scales = torch.exp2(weight.scale_exponent.float())
    return ((blocks * scales[..., None]).reshape(n, k).to(torch.bfloat16).contiguous(),)


def _mxfp8_linear_sm90_accepts(weight: QuantizedWeight) -> bool:
    return weight.out_features >= 128


@ops.mxfp8_linear.register(
    "triton_bf16_sm90",
    device=DeviceSpec("cuda"),
    requires=[Feature.TRITON, Feature.FP8_E4M3, Feature.WGMMA],
    priority=1,
    prepare=_prepare_mxfp8_bf16,
    accepts=_mxfp8_linear_sm90_accepts,
)
def _mxfp8_linear_sm90_impl(activation: QuantizedTensor, bias: Tensor | None, weight_bf16: Tensor) -> Tensor:
    a_mat = activation.matrix().contiguous()
    a_bf16 = dequant_static_bf16(a_mat, activation.scale_exponent.contiguous())
    return F.linear(a_bf16, weight_bf16, None if bias is None else bias.to(torch.bfloat16))


def _scaled_mm_sm90_eligible(a: Tensor, b_t: Tensor, a_scale: Tensor, b_scale: Tensor, bias: Tensor | None = None) -> bool:
    return (
        a.ndim == 2
        and b_t.ndim == 2
        and a.dtype == torch.float8_e4m3fn
        and b_t.dtype == torch.float8_e4m3fn
        and a.shape[1] == b_t.shape[0]
        and a.shape[1] > 128
        and a.shape[1] % 32 == 0
        and a.is_contiguous()
        and b_t.t().is_contiguous()
        and a_scale.is_contiguous()
        and b_scale.is_contiguous()
    )


@ops.mxfp8_scaled_mm.register(
    "triton_bf16_sm90",
    device=DeviceSpec("cuda"),
    requires=[Feature.TRITON, Feature.FP8_E4M3, Feature.WGMMA],
    priority=1,
    when=_scaled_mm_sm90_eligible,
)
def _mxfp8_scaled_mm_sm90_impl(
    a: Tensor, b_t: Tensor, a_scale: Tensor, b_scale: Tensor, bias: Tensor | None = None
) -> Tensor:
    a_bf16 = dequant_swizzled_bf16(a, a_scale)
    b_bf16 = dequant_swizzled_bf16(b_t.t(), b_scale)
    return F.linear(a_bf16, b_bf16, None if bias is None else bias.to(torch.bfloat16))
