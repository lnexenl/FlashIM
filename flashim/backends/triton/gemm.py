# Portions adapted from RoMaV2 (MIT, Copyright (c) 2025 Johan Edstedt); see THIRD_PARTY_NOTICES.md.
"""GEMM kernels: FP8 (E4M3) GEMM with block-32 scales for shapes cuBLAS MXFP8 cannot take,
and a small-N BF16 -> FP32 linear."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra import libdevice

from flashim import ops
from flashim.backends.triton._libdevice import gelu_erf, gelu_launch_kwargs, torch_gelu_libdevice
from flashim.backends.triton.quantize import gelu_quantize, to_e4m3
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature, platform_for
from flashim.quant.tensor import QuantizedTensor, QuantizedWeight


def _is_sm89(device: torch.device) -> bool:
    """Launch configs tuned on Ada (an L20) apply to that architecture only."""
    return platform_for(device).capability == (8, 9)


def _is_sm90(device: torch.device) -> bool:
    """Hopper (measured on an H20). Triton lowers ``tl.dot`` tiles of 64+ rows to wgmma there and smaller ones to
    mma.sync; the two E4M3 MMAs round differently (wgmma differs from the exactly rounded BF16 result in 2.6% of a
    256 -> 1024 linear's outputs, mma.sync in 4 of 4.2M), so FP8 kernels are bit-identical only within a row class."""
    return platform_for(device).capability == (9, 0)


@triton.jit
def _fp8_gemm_kernel(
    a_ptr,
    a_scale_ptr,
    b_ptr,
    b_scale_ptr,
    bias_ptr,
    out_ptr,
    rows,
    N,
    K: tl.constexpr,
    K_BLOCKS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Static-scale activation x per-row-block weight FP8 GEMM, BF16 output."""
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid - pid_m * num_pid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < N
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        for k_tile in tl.static_range(BLOCK_K // 32):
            offs_k = k0 + k_tile * 32 + tl.arange(0, 32)
            kb = k0 // 32 + k_tile
            a_bits = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0)
            a_scale = tl.exp2(tl.load(a_scale_ptr + kb).to(tl.float32))
            b_bits = tl.load(b_ptr + offs_n[:, None] * K + offs_k[None, :], mask=mask_n[:, None], other=0.0)
            b_scale_exp = tl.load(b_scale_ptr + offs_n * K_BLOCKS + kb, mask=mask_n, other=-127)
            b_scale = tl.exp2(b_scale_exp.to(tl.float32))
            accumulator += tl.dot(a_bits, tl.trans(b_bits)) * (a_scale * b_scale[None, :])
    if HAS_BIAS:
        accumulator += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        accumulator.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _gemm_config(rows: int, k: int, n: int) -> tuple[int, int, int, int, int]:
    """Shape-deterministic launch config (RoMaV2 ``select_gemm_config``)."""
    block_k = 32 if rows <= 1024 else (64 if k % 64 == 0 else 32)
    if n >= 128 and rows >= 64:
        block_m = 64
    elif rows >= 128:
        block_m = 128
    elif rows >= 64:
        block_m = 64
    elif rows >= 32:
        block_m = 32
    else:
        block_m = 16
    block_n = 128 if n >= 128 else (64 if n >= 64 else 32)
    return block_m, block_n, block_k, 4, 4 if k >= 2048 else 3


def _gemm_config_sm89(rows: int, k: int, n: int) -> tuple[int, int, int, int, int]:
    """Ada (measured on an L20, where this kernel is the main MXFP8 linear, over block_m {32, 64, 128} x block_n
    {64, 128, 256} x block_k {32, 64, 128} x 4 / 8 warps x 2-4 stages; every config is bit-identical): 128 x 64 tiles
    with one 32-wide K block per iteration win on the transformer / conv-as-GEMM shapes, e.g. 2505 x 4096 -> 1024
    0.181 -> 0.148 ms, 5377 x 4096 -> 1024 0.354 -> 0.280, 5000 x 3072 -> 768 0.188 -> 0.152, 16464 x 4608 -> 512
    0.515 -> 0.440, and 1.07-1.09x with N = 3072 / 4096. An activation matrix far larger than L2 (65856 x 2304
    -> 256) loses with 64-wide N tiles (0.531 ms: it is re-read per N tile) and keeps 64 x 128 x 64 with 3 stages
    (0.482 -> 0.439 ms). N = 256 at 16500 rows is flat, and smaller shapes were not measured: both keep
    :func:`_gemm_config`."""
    if rows * k >= 1 << 27 and n >= 128:
        return 64, 128, 64 if k % 64 == 0 else 32, 4, 3
    if rows >= 2048 and n >= 512:
        return 128, 64, 32, 4, 3
    return _gemm_config(rows, k, n)


def _gemm_config_sm90(rows: int, k: int, n: int) -> tuple[int, int, int, int, int]:
    """Hopper (measured on an H20 over block_m {32, 64, 128} x block_n {64, 128, 256} x block_k {32, 64}): the 64 x 128
    wgmma tiles of :func:`_gemm_config` with one 32-wide K block per iteration and 3 stages, bit-identical to its
    64-wide K blocks: 2505 x 1024 -> 4096 0.135 -> 0.120 ms, 5377 x 4096 -> 1024 0.340 -> 0.316, 5000 x 3072 -> 768
    0.166 -> 0.134, 16464 x 4608 -> 512 0.501 -> 0.372, 65856 x 2304 -> 256 0.406 -> 0.354, 2505 x 4096 -> 1024 0.223
    -> 0.209 (64-wide K with 3 stages: 0.185 there, slower on the others). The Ada pick (128 x 64) loses here (0.175 /
    0.382 / 0.214 / 0.586 / 0.587 ms), and 32-row tiles (mma.sync) are 2-2.7x slower. Up to 1024 rows is flat and
    N < 128 was not measured: both keep :func:`_gemm_config`."""
    block_m, block_n, block_k, num_warps, num_stages = _gemm_config(rows, k, n)
    if rows > 1024 and n >= 128:
        return block_m, block_n, 32, num_warps, 3
    return block_m, block_n, block_k, num_warps, num_stages


_GEMM_CONFIGS = {(8, 9): _gemm_config_sm89, (9, 0): _gemm_config_sm90}


def fp8_gemm_bf16(
    activation: QuantizedTensor, weight: QuantizedWeight, bias: Tensor | None, config: tuple | None = None
) -> Tensor:
    """``[rows, K] x [N, K]^T`` with static activation scales; padded BF16 output."""
    matrix = activation.matrix().contiguous()
    rows = matrix.shape[0]
    n, k = weight.out_features, weight.in_features
    out = torch.empty(rows, n, device=matrix.device, dtype=torch.bfloat16)
    if config is None:
        config = _GEMM_CONFIGS.get(platform_for(matrix.device).capability, _gemm_config)(rows, k, n)
    block_m, block_n, block_k, num_warps, num_stages = config
    _fp8_gemm_kernel[(triton.cdiv(rows, block_m) * triton.cdiv(n, block_n),)](
        matrix,
        activation.scale_exponent,
        weight.values,
        weight.scale_exponent,
        bias if bias is not None else out,
        out,
        rows,
        n,
        K=k,
        K_BLOCKS=k // 32,
        HAS_BIAS=bias is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


# -- dynamic block-scaled MXFP8 GEMM (F.scaled_mm operands) without block-scaled MMA --------------------


@triton.jit
def _swizzled_scale(scale_ptr, row, group, mask, SCALE_TILES: tl.constexpr):
    """``2**e`` of (``row``, 32-block ``group``) read from cuBLAS' ``SWIZZLE_32_4_4`` E8M0 bytes
    (``mx.swizzle_scales``; the layout ``depthwise5x5_relu_mxfp8`` writes)."""
    in_tile = row % 128
    offset = ((row // 128) * SCALE_TILES + group // 4) * 512 + (in_tile % 32) * 16 + (in_tile // 32) * 4 + group % 4
    return tl.exp2(tl.load(scale_ptr + offset, mask=mask, other=0).to(tl.float32) - 127.0)


@triton.jit
def _mxfp8_scaled_mm_kernel(
    a_ptr,
    a_scale_ptr,
    b_ptr,
    b_scale_ptr,
    bias_ptr,
    out_ptr,
    rows,
    N,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``[rows, K] x [N, K]^T`` with one E8M0 scale per (row, 32 elements) on both operands, BF16 output: one E4M3
    ``mma.sync`` per 32-wide block of ``K``, its FP32 result scaled by the outer product of the two blocks' scales
    (sm_89 / sm_90 have E4M3 MMA but no block-scaled one)."""
    GROUPS: tl.constexpr = K // 32
    SCALE_TILES: tl.constexpr = (GROUPS + 3) // 4
    offs_m = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < N
    k32 = tl.arange(0, 32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for group in range(GROUPS):
        offs_k = group * 32 + k32
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptr + offs_n[None, :] * K + offs_k[:, None], mask=mask_n[None, :], other=0.0)
        a_scale = _swizzled_scale(a_scale_ptr, offs_m, group, mask_m, SCALE_TILES)
        b_scale = _swizzled_scale(b_scale_ptr, offs_n, group, mask_n, SCALE_TILES)
        accumulator += tl.dot(a, b) * (a_scale[:, None] * b_scale[None, :])
    if HAS_BIAS:
        accumulator += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        accumulator.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _scaled_mm_config(k: int, n: int) -> dict[str, int]:
    """Measured on an L20 on RoMaV2's refiner pointwise calls (``K = N``; block_m / block_n in {32, 64, 128}, 4 / 8
    warps, 1-3 stages, interleaved with the previous 64 x 64, 2-stage tiles; all bit-identical): 128 x 128 with 3
    stages is best or tied everywhere, and 1.4-1.9x faster at K = 128 (262144 rows 0.141 -> 0.100 ms, 160000 rows
    0.097 -> 0.050 ms: the 4-iteration K loop does not amortize 64 x 64 tiles); K = 512 (65536 rows 0.225 ms) and
    K = 32 are flat. A BF16 cuBLAS ``addmm`` of the K = 512 / 128 shapes takes about 0.40 / 0.25 ms."""
    return {"block_m": 128, "block_n": min(128, max(16, triton.next_power_of_2(n))), "num_warps": 4, "num_stages": 3}


def mxfp8_scaled_mm(
    a: Tensor, b_t: Tensor, a_scale: Tensor, b_scale: Tensor, bias: Tensor | None = None, *, tile: dict | None = None
) -> Tensor:
    rows, k = a.shape
    n = b_t.shape[1]
    out = torch.empty((rows, n), device=a.device, dtype=torch.bfloat16)
    tile = tile or _scaled_mm_config(k, n)
    block_n = tile["block_n"]
    _mxfp8_scaled_mm_kernel[(triton.cdiv(rows, tile["block_m"]), triton.cdiv(n, block_n))](
        a,
        a_scale.view(torch.uint8),
        b_t.t(),
        b_scale.view(torch.uint8),
        bias if bias is not None else out,
        out,
        rows,
        n,
        K=k,
        HAS_BIAS=bias is not None,
        BLOCK_M=tile["block_m"],
        BLOCK_N=block_n,
        num_warps=tile["num_warps"],
        num_stages=tile["num_stages"],
    )
    return out


@triton.jit
def _linear_fp32_small_n_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, rows, K: tl.constexpr, P: tl.constexpr, BM: tl.constexpr
):
    """``out = x @ w.T + b`` for small ``P``: BF16 ``x`` tile in registers, one exact-FP32
    FMA reduction per output channel (cuBLAS's FP32 GEMM is inefficient for ``N ~ 12``)."""
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    valid = row < rows
    k = tl.arange(0, K)
    x = tl.load(x_ptr + row[:, None] * K + k[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
    for p in tl.static_range(P):
        out = tl.sum(x * tl.load(w_ptr + p * K + k)[None, :], axis=1) + tl.load(b_ptr + p)
        tl.store(out_ptr + row * P + p, out, mask=valid)


def linear_fp32_small_n(x: Tensor, weight: Tensor, bias: Tensor, *, block_m: int = 128, num_warps: int = 4) -> Tensor:
    *lead, k = x.shape
    p = weight.shape[0]
    rows = x.numel() // k
    out = torch.empty((*lead, p), device=x.device, dtype=torch.float32)
    _linear_fp32_small_n_kernel[(triton.cdiv(rows, block_m),)](
        x, weight.float().contiguous(), bias.float().contiguous(), out, rows, K=k, P=p, BM=block_m,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _int8_gemm_kernel(
    a_ptr,
    b_ptr,
    a_scale_ptr,
    w_scale_ptr,
    bias_ptr,
    out_ptr,
    res_ptr,
    rows,
    N,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RELU: tl.constexpr,
    GELU: tl.constexpr,
    RESIDUAL: tl.constexpr,
    ROW_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    OUT_FP16: tl.constexpr = False,
    EVEN_K: tl.constexpr = False,
):
    """``int8[M,K] x int8[N,K]^T`` with INT32 accumulation; epilogue ``acc * (a_scale * w_scale[n]) + bias`` (then ReLU
    with ``RELU``: it commutes with the BF16 rounding, so it equals a separate ReLU pass bit for bit). ``ROW_SCALE``:
    ``a_scale`` holds one scale per row (dynamic per-token activations) instead of one value. ``GELU`` / ``RESIDUAL``
    (the reference's order): round to BF16 first, as the separate ``nn.Linear`` output would be, then ``nn.GELU`` (FP32
    math, launch with the libdevice of :mod:`flashim.backends.triton._libdevice`) and / or ``res + out`` (BF16
    ``res`` ``[rows, N]``), each rounded once more: the unfused ops' rounding points."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(rows, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * num_pid_n)
    first_m = group * GROUP_M
    group_size = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size)
    pid_n = (pid % (GROUP_M * num_pid_n)) // group_size
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < rows
    mask_n = offs_n < N
    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None]
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
        else:
            k_mask = offs_k < K - k0
            a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0)
            b = tl.load(b_ptrs, mask=mask_n[None, :] & k_mask[:, None], other=0)
        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    if ROW_SCALE:
        scale = (tl.load(a_scale_ptr + offs_m, mask=mask_m, other=0.0)[:, None]
                 * tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0)[None, :])
    else:
        scale = (tl.load(a_scale_ptr) * tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0))[None, :]
    if HAS_BIAS:  # explicit FMA: the compiler contracted `acc * scale + bias` for most tile configs but not all,
        # so the output bits depended on which config autotuning picked; one rounding for every config instead
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        out = tl.fma(accumulator.to(tl.float32), scale, bias[None, :])
    else:
        out = accumulator.to(tl.float32) * scale
    if RELU:
        out = tl.maximum(out, 0.0)
    offsets = offs_m[:, None].to(tl.int64) * N + offs_n[None, :]
    mask = mask_m[:, None] & mask_n[None, :]
    out_tl = tl.float16 if OUT_FP16 else tl.bfloat16
    if GELU or RESIDUAL:
        out = out.to(out_tl).to(tl.float32)
        if GELU:
            out = gelu_erf(out).to(out_tl).to(tl.float32)
        if RESIDUAL:
            out = tl.load(res_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + out
    tl.store(out_ptr + offsets, out.to(out_tl), mask=mask)


_DEVICE_INFO: dict[int, tuple[tuple[int, int] | None, int]] = {}
_INT8_GEMM_LAUNCH_CACHE: dict[tuple, tuple] = {}
_GET_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _device_info(device: torch.device) -> tuple[tuple[int, int] | None, int]:
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    info = _DEVICE_INFO.get(idx)
    if info is None:
        cap = platform_for(device).capability
        sms = torch.cuda.get_device_properties(idx).multi_processor_count if device.type == "cuda" else 0
        info = (cap, sms)
        _DEVICE_INFO[idx] = info
    return info


def _int8_gemm_config(
    rows: int, n: int, small_tiles: bool = False, four_warps: bool = False, *, k: int = 0, sm90: bool = False,
    sm120: bool = False, gelu: bool = False, residual: bool = False, num_sms: int = 0,
) -> tuple[int, int, int, int, int]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages). ``small_tiles`` (sm_89, sm_90): 4-warp 64-row tiles
    measured faster than 128 x 128 with 8 warps on an L20 (exact INT32 accumulation: bit-identical), e.g. 2505 x 1024
    -> 3072 0.088 -> 0.077 ms, 2505 x 4096 -> 1024 0.114 -> 0.103, 131072 x 512 -> 512 0.341 -> 0.320 (64 x 128); N <=
    256 is flat. ``four_warps`` (sm_87): on a Jetson AGX Orin the 128 x 128 tile wins, with 4 warps instead
    of 8 (the 64-row picks above are 7-25% slower there): 2505 x 1024 -> 1024 0.126 -> 0.121 ms, 2505 x 1024 -> 4096
    0.489 -> 0.451, 2505 x 4096 -> 1024 0.410 -> 0.368, 10020 x 1024 -> 1024 0.480 -> 0.440, 131072 x 512 -> 512 1.734 ->
    1.693. ``sm90`` (Hopper: H800 132 SMs / H20 78 SMs): for ``k >= 128``, ``BLOCK_K=128`` issues four INT8 ``wgmma``
    instructions per K-step and beats ``BLOCK_K=64`` across all shapes (measured on H800, bit-identical):
    ``(128, 128, 128, 8, 3)`` when the grid fills at least one wave of SMs (5377x4096->1024 104.3 -> 52.0 us = 869 TOPS,
    2505x1024->4096 47.6 -> 30.6 us, 16464x4608->512 163.1 -> 74.6 us), ``(64, 64, 128, 4, 4)`` when fewer 128x128 tiles
    exist (768x4096->1024 37.4 -> 16.6 us, 1024x256->256 8.5 -> 6.3 us); fused ``gelu`` / ``residual`` use 64x128 or
    128x64 with 4 warps to avoid register spills (r=255, sp=18 on 128x128 -> r<=164, sp=0: 5377x1024->4096+gelu
    114.3 -> 87.6 us, 5377x4096->1024+res 94.1 -> 55.1 us, 2402x4096->1024+res 41.1 -> 28.5 us, 768x1024->4096+gelu
    30.2 -> 16.6 us). Small-K (``k < 128``) keeps the H20 1x1 decoder rule (64x64x64, or 128x64 for ``n <= 32``).
    ``sm120`` (RTX 5070 Ti): 128 x 64 x 64 with 4 warps avoids under-utilizing the 70 SMs on medium shapes
    (512 <= rows <= 1536, 512 <= n <= 1536: 1536x4096->1024 67.5 -> 61.6 us, 768x768->1536 26.8 -> 24.4 us). Exact
    (INT32 accumulation: bit-identical)."""
    if sm90 and k >= 128:
        sms = num_sms or 132
        if gelu:
            if rows >= 2048:
                return 128, 64, 128, 4, 3
            if ((rows + 63) // 64) * ((n + 127) // 128) >= sms:
                return 64, 128, 128, 4, 3
            return 64, 64, 128, 4, 4 if k >= 512 else 3
        if residual:
            if ((rows + 63) // 64) * ((n + 127) // 128) >= sms:
                return 64, 128, 128, 4, 3
            return 64, 64, 128, 4, 4 if k >= 512 else 3
        if ((rows + 127) // 128) * ((n + 127) // 128) >= sms:
            return 128, 128, 128, 8, 3
        return 64, 64, 128, 4, 4 if k >= 512 else 3
    if sm90 and rows >= 2048 and n < 512:
        tiny = n <= 32
        return 128 if tiny else 64, 64, 128 if tiny and k >= 96 else 64, 4, 3
    if small_tiles and rows >= 2048 and n >= 512:
        return 64, 128 if rows >= 32768 else 64, 64, 4, 3
    if sm120 and 512 <= rows <= 1536 and 512 <= n <= 1536:
        return 128, 64, 64, 4, 3
    if rows >= 512:
        return 128, 128, 64, 4 if four_warps else 8, 3
    if rows >= 128:
        return 64, 128, 64, 4, 4
    return 32, 64, 128, 4, 3


def int8_gemm_bf16(
    a: Tensor, weight: Tensor, a_scale: Tensor, w_scale: Tensor, bias: Tensor | None, config=None, *, relu: bool = False,
    gelu: bool = False, residual: Tensor | None = None, out_dtype: torch.dtype | None = None,
) -> Tensor:
    """``[rows, K] int8 x [N, K] int8^T`` -> BF16/FP16 ``[rows, N]`` with the dequantizing epilogue fused; ``a_scale``:
    one FP32 value or ``[rows, 1]`` (contiguous) per-row scales; ``gelu`` / ``residual``: see :func:`_int8_gemm_kernel`."""
    rows, k = a.shape
    n = weight.shape[0]
    dtype = out_dtype if out_dtype is not None else (residual.dtype if residual is not None else torch.bfloat16)
    out = torch.empty(rows, n, device=a.device, dtype=dtype)
    if torch.compiler.is_compiling():
        cap = platform_for(a.device).capability
        num_sms = 132 if cap == (9, 0) else 0
    else:
        cap, num_sms = _device_info(a.device)
    sm90 = cap == (9, 0)
    block_m, block_n, block_k, num_warps, num_stages = config or _int8_gemm_config(
        rows, n, cap in ((8, 9), (9, 0)), cap == (8, 7), k=k, sm90=sm90, sm120=cap == (12, 0),
        gelu=gelu, residual=residual is not None, num_sms=num_sms,
    )
    has_bias = bias is not None
    has_res = residual is not None
    row_scale = a_scale.numel() != 1
    even_k = k % block_k == 0
    group_m = 4 if sm90 and block_m == 128 and block_n == 128 else 8
    out_fp16 = dtype == torch.float16
    grid_x = ((rows + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
    bias_t = bias if has_bias else out
    res_t = residual if has_res else out

    # Eager fast path: invoke the cached Triton CompiledKernel directly (~4 us vs ~14 us through JITFunction)
    # when all pointers are 16-byte aligned. Under torch.compile, always trace the standard JITFunction call.
    if not torch.compiler.is_compiling() and _GET_RAW_STREAM is not None:
        aligned = (
            (a.data_ptr() | weight.data_ptr() | a_scale.data_ptr() | w_scale.data_ptr()
             | out.data_ptr() | bias_t.data_ptr() | res_t.data_ptr()) & 15
        ) == 0
        if aligned:
            dev_idx = a.device.index
            if dev_idx is None:
                dev_idx = torch.cuda.current_device()
            key = (
                dev_idx, k, has_bias, relu, gelu, has_res, row_scale, even_k,
                block_m, block_n, block_k, group_m, out_fp16, num_warps, num_stages,
                bias_t.dtype, rows == 1, (rows & 15) == 0, n == 1, (n & 15) == 0,
            )
            cached = _INT8_GEMM_LAUNCH_CACHE.get(key)
            if cached is not None:
                run_fn, fn_handle, packed_md = cached
                run_fn(
                    grid_x, 1, 1, _GET_RAW_STREAM(dev_idx), fn_handle, packed_md, None, None, None,
                    a, weight, a_scale, w_scale, bias_t, out, res_t, rows, n,
                    k, has_bias, relu, gelu, has_res, row_scale,
                    block_m, block_n, block_k, group_m, out_fp16, even_k,
                )
                return out
            ck = _int8_gemm_kernel[(grid_x,)](
                a, weight, a_scale, w_scale, bias_t, out, res_t, rows, n,
                K=k, HAS_BIAS=has_bias, RELU=relu, GELU=gelu, RESIDUAL=has_res, ROW_SCALE=row_scale,
                BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=group_m,
                OUT_FP16=out_fp16, EVEN_K=even_k, num_warps=num_warps, num_stages=num_stages,
                **(gelu_launch_kwargs(a.device) if gelu else {}),
            )
            if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
                _INT8_GEMM_LAUNCH_CACHE[key] = (ck.run, ck.function, ck.packed_metadata)
            return out

    _int8_gemm_kernel[(grid_x,)](
        a,
        weight,
        a_scale,
        w_scale,
        bias_t,
        out,
        res_t,
        rows,
        n,
        K=k,
        HAS_BIAS=has_bias,
        RELU=relu,
        GELU=gelu,
        RESIDUAL=has_res,
        ROW_SCALE=row_scale,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=group_m,
        OUT_FP16=out_fp16,
        EVEN_K=even_k,
        num_warps=num_warps,
        num_stages=num_stages,
        **(gelu_launch_kwargs(a.device) if gelu else {}),
    )
    return out


# Store modes of :func:`int8_gemm_store` (the INT8 transformer glue of LightGlue, models/lightglue/int8_glue.py).
STORE_QUANTIZE, STORE_SWAPPED, STORE_BOTH, STORE_QKV_ROPE = 1, 2, 3, 4


@triton.jit
def _int8_gemm_store_kernel(
    a_ptr, b_ptr, a_scale_ptr, w_scale_ptr, bias_ptr, out_ptr, out2_ptr, aux_ptr, aux2_ptr, rows, N,
    K: tl.constexpr, HAS_BIAS: tl.constexpr, MODE: tl.constexpr, LDO: tl.constexpr, HALF, HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr = False,
):
    """:func:`_int8_gemm_kernel`'s ``y = bf16(acc * a_scale * w_scale[n] + bias)`` (static ``a_scale``), stored by
    ``MODE``: ``STORE_QUANTIZE`` static INT8 of ``y`` (scale at ``aux``: reciprocal multiply, half to even, +-127, as
    ``quantize_int8``) into ``out`` with row stride ``LDO``; ``STORE_SWAPPED`` ``y`` at row ``(m + HALF) % (2 HALF)``
    of ``out2`` (``y.view(2, HALF, N).flip(0)``), ``STORE_BOTH`` that and ``y`` into ``out``; ``STORE_QKV_ROPE`` the
    columns ``[q | k | v]`` (``HEADS * HEAD_DIM`` each) with interleaved RoPE on q / k (``aux`` / ``aux2``: cos / sin,
    ``[rows, HEAD_DIM]``; ``t * cos + rotate_pairs(t) * sin`` with separately rounded products, as
    ``rope_qk_interleaved``'s kernel) scattered into ``out [3, rows / HALF, HEADS, HALF, HEAD_DIM]``."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(rows, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * num_pid_n)
    first_m = group * GROUP_M
    group_size = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size)
    pid_n = (pid % (GROUP_M * num_pid_n)) // group_size
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < rows
    mask_n = offs_n < N
    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None]
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
        else:
            k_mask = offs_k < K - k0
            a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0)
            b = tl.load(b_ptrs, mask=mask_n[None, :] & k_mask[:, None], other=0)
        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    scale = (tl.load(a_scale_ptr) * tl.load(w_scale_ptr + offs_n, mask=mask_n, other=0.0))[None, :]
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        out = tl.fma(accumulator.to(tl.float32), scale, bias[None, :])
    else:
        out = accumulator.to(tl.float32) * scale
    out = out.to(tl.bfloat16).to(tl.float32)
    mask = mask_m[:, None] & mask_n[None, :]
    rows64 = offs_m[:, None].to(tl.int64)
    if MODE == 1:
        quantized = libdevice.rint(out * (1.0 / tl.load(aux_ptr)))
        tl.store(out_ptr + rows64 * LDO + offs_n[None, :], tl.maximum(tl.minimum(quantized, 127.0), -127.0).to(tl.int8),
                 mask=mask)
    elif MODE == 2 or MODE == 3:
        swapped = ((offs_m + HALF) % (2 * HALF)).to(tl.int64)[:, None] * N + offs_n[None, :]
        if MODE == 3:
            tl.store(out_ptr + rows64 * N + offs_n[None, :], out.to(tl.bfloat16), mask=mask)
        tl.store(out2_ptr + swapped, out.to(tl.bfloat16), mask=mask)
    else:
        C: tl.constexpr = HEADS * HEAD_DIM
        d = offs_n % HEAD_DIM
        table = rows64 * HEAD_DIM + d[None, :]
        cos = tl.load(aux_ptr + table, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(aux2_ptr + table, mask=mask, other=0.0).to(tl.float32)
        even, odd = tl.split(tl.reshape(out, (BLOCK_M, BLOCK_N // 2, 2)))
        rotated = tl.reshape(tl.join(-odd, even), (BLOCK_M, BLOCK_N))  # (-x1, x0, -x3, x2, ...)
        roped = libdevice.add_rn(libdevice.mul_rn(out, cos), libdevice.mul_rn(rotated, sin))
        out = tl.where((offs_n < 2 * C)[None, :], roped, out)
        which = offs_n // C
        head = (offs_n % C) // HEAD_DIM
        image = offs_m // HALF
        token = offs_m % HALF
        num_images = rows // HALF
        dst = ((((which[None, :] * num_images + image[:, None]) * HEADS + head[None, :]).to(tl.int64) * HALF
                + token[:, None]) * HEAD_DIM + d[None, :])
        tl.store(out_ptr + dst, out.to(tl.bfloat16), mask=mask)


def int8_gemm_store(
    a: Tensor, weight: Tensor, a_scale: Tensor, w_scale: Tensor, bias: Tensor | None, mode: int, *, out: Tensor,
    out2: Tensor | None = None, aux: Tensor | None = None, aux2: Tensor | None = None, half: int = 1, heads: int = 1,
    head_dim: int = 1,
) -> None:
    """:func:`_int8_gemm_store_kernel` with :func:`int8_gemm_bf16`'s tiles (exact INT32 accumulation and the same
    epilogue rounding, so the stored values do not depend on them)."""
    rows, k = a.shape
    n = weight.shape[0]
    if torch.compiler.is_compiling():
        cap = platform_for(a.device).capability
        num_sms = 132 if cap == (9, 0) else 0
    else:
        cap, num_sms = _device_info(a.device)
    sm90 = cap == (9, 0)
    block_m, block_n, block_k, num_warps, num_stages = _int8_gemm_config(
        rows, n, cap in ((8, 9), (9, 0)), cap == (8, 7), k=k, sm90=sm90, num_sms=num_sms,
    )
    _int8_gemm_store_kernel[(triton.cdiv(rows, block_m) * triton.cdiv(n, block_n),)](
        a, weight, a_scale, w_scale, bias if bias is not None else out, out, out2 if out2 is not None else out,
        aux if aux is not None else out, aux2 if aux2 is not None else out, rows, n, K=k, HAS_BIAS=bias is not None,
        MODE=mode, LDO=out.stride(0) if mode == STORE_QUANTIZE else 0, HALF=half, HEADS=heads, HEAD_DIM=head_dim,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8, EVEN_K=k % block_k == 0,
        num_warps=num_warps, num_stages=num_stages,
    )


@triton.jit
def _linear_fp32_split_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, rows, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    """``out = x @ w.T + b`` with BF16 ``x`` and FP32 ``w`` on tensor cores: ``w = hi + lo`` (two BF16
    halves, ~16 mantissa bits), two BF16 ``tl.dot`` per tile, FP32 accumulation and output."""
    offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
    offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
    mask_m = offs_m < rows
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :], mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None], mask=mask_n[None, :], other=0.0)
        hi = w.to(tl.bfloat16)
        lo = (w - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(a, hi, acc)
        acc = tl.dot(a, lo, acc)
    acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
    tl.store(out_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


def linear_fp32_split(x: Tensor, weight: Tensor, bias: Tensor, *, bm: int = 64, bn: int = 64, num_warps: int = 4) -> Tensor:
    *lead, k = x.shape
    n = weight.shape[0]
    rows = x.numel() // k
    out = torch.empty((*lead, n), device=x.device, dtype=torch.float32)
    _linear_fp32_split_kernel[(triton.cdiv(rows, bm), triton.cdiv(n, bn))](
        x, weight.float().contiguous(), bias.float().contiguous(), out, rows, n, K=k, BM=bm, BN=bn,
        BK=min(64, k), num_warps=num_warps,
    )
    return out


# -- fused MXFP8 GELU MLP: quantize(GELU(x W1^T + b1)) W2^T, hidden kept on chip ------------------------


@triton.jit
def _mxfp8_gelu_mlp_kernel(
    x_ptr,
    x_exponent_ptr,
    w1_ptr,
    w1_scale_ptr,
    b1_ptr,
    hidden_exponent_ptr,
    w2_ptr,
    w2_scale_ptr,
    out_ptr,
    rows,
    K1: tl.constexpr,
    HIDDEN: tl.constexpr,
    N2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One ``BLOCK_M`` row tile: for each ``BLOCK_H`` hidden chunk, ``h = x W1_chunk^T`` (block-scaled MMA),
    rounded to BF16, ``+ b1``, exact GELU, rounded to BF16, statically quantized to E4M3 with the hidden
    exponents, then accumulated into ``h W2_chunk^T``. BF16 output without W2's bias.

    Rounding points match cuBLAS linear1 (BF16 output) -> ``gelu_quantize(input_bias=b1)`` -> cuBLAS linear2.
    """
    K1_GROUPS: tl.constexpr = K1 // 32
    H_GROUPS: tl.constexpr = BLOCK_H // 32
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    k1 = tl.arange(0, K1)
    n2 = tl.arange(0, N2)
    hcol = tl.arange(0, BLOCK_H)
    x = tl.load(x_ptr + offs_m.to(tl.int64)[:, None] * K1 + k1[None, :], mask=mask_m[:, None], other=0.0)
    x_scale = (tl.load(x_exponent_ptr + tl.arange(0, K1_GROUPS)).to(tl.int32) + 127).to(tl.uint8)
    x_scale = tl.broadcast_to(x_scale[None, :], (BLOCK_M, K1_GROUPS))
    acc = tl.zeros((BLOCK_M, N2), dtype=tl.float32)
    for h0 in range(0, HIDDEN, BLOCK_H):
        # W1 rows [h0, h0 + BLOCK_H) as the [K1, BLOCK_H] operand, scales [BLOCK_H, K1/32].
        w1 = tl.load(w1_ptr + (h0 + hcol)[None, :] * K1 + k1[:, None])
        w1_scale = tl.load(w1_scale_ptr + (h0 + hcol)[:, None] * K1_GROUPS + tl.arange(0, K1_GROUPS)[None, :])
        hidden = tl.dot_scaled(x, x_scale, "e4m3", w1, w1_scale, "e4m3")
        hidden = hidden.to(tl.bfloat16).to(tl.float32) + tl.load(b1_ptr + h0 + hcol).to(tl.float32)[None, :]
        hidden = 0.5 * hidden * (1.0 + tl.math.erf(hidden * 0.7071067811865476))
        hidden = hidden.to(tl.bfloat16).to(tl.float32)
        exponent = tl.load(hidden_exponent_ptr + h0 // 32 + tl.arange(0, H_GROUPS)).to(tl.float32)
        blocks = tl.reshape(hidden, (BLOCK_M, H_GROUPS, 32)) * tl.exp2(-exponent)[None, :, None]
        quantized = tl.reshape(tl.maximum(tl.minimum(blocks, 448.0), -448.0), (BLOCK_M, BLOCK_H)).to(tl.float8e4nv)
        h_scale = tl.broadcast_to((exponent.to(tl.int32) + 127).to(tl.uint8)[None, :], (BLOCK_M, H_GROUPS))
        # W2 columns [h0, h0 + BLOCK_H) as the [BLOCK_H, N2] operand, scales [N2, BLOCK_H/32].
        w2 = tl.load(w2_ptr + n2[None, :] * HIDDEN + (h0 + hcol)[:, None])
        w2_scale = tl.load(
            w2_scale_ptr + n2[:, None] * (HIDDEN // 32) + h0 // 32 + tl.arange(0, H_GROUPS)[None, :]
        )
        acc = tl.dot_scaled(quantized, h_scale, "e4m3", w2, w2_scale, "e4m3", acc)
    out_ptrs = out_ptr + offs_m.to(tl.int64)[:, None] * N2 + n2[None, :]
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None])


MLP_TILE = {"block_m": 64, "block_h": 64, "num_warps": 4, "num_stages": 1}


def mxfp8_gelu_mlp(
    x: QuantizedTensor, w1: QuantizedWeight, b1: Tensor, hidden_exponent: Tensor, w2: QuantizedWeight
) -> Tensor:
    rows, k1 = x.rows, x.channels
    hidden, n2 = w1.out_features, w2.out_features
    out = torch.empty((rows, n2), device=x.device, dtype=torch.bfloat16)
    tile = MLP_TILE
    _mxfp8_gelu_mlp_kernel[(triton.cdiv(rows, tile["block_m"]),)](
        x.matrix(),
        x.scale_exponent,
        w1.values,
        (w1.scale_exponent.to(torch.int32) + 127).to(torch.uint8),
        b1.float(),
        hidden_exponent,
        w2.values,
        (w2.scale_exponent.to(torch.int32) + 127).to(torch.uint8),
        out,
        rows,
        K1=k1,
        HIDDEN=hidden,
        N2=n2,
        BLOCK_M=tile["block_m"],
        BLOCK_H=tile["block_h"],
        num_warps=tile["num_warps"],
        num_stages=tile["num_stages"],
    )
    return out


@triton.jit
def _mxfp8_gelu_mlp_mma_kernel(
    x_ptr,
    x_exponent_ptr,
    w1_ptr,
    w1_exponent_ptr,
    b1_ptr,
    hidden_exponent_ptr,
    w2_ptr,
    w2_exponent_ptr,
    out_ptr,
    rows,
    K1: tl.constexpr,
    HIDDEN: tl.constexpr,
    N2: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """``_mxfp8_gelu_mlp_kernel`` without block-scaled MMA (sm_89 / sm_90: E4M3 ``mma.sync`` only): the hidden
    chunk is one 32-wide scale block, every E4M3 MMA covers exactly one block of ``K`` and its FP32 result is scaled
    by the two blocks' exponents. Same rounding points (BF16 hidden, ``+ b1``, exact GELU, BF16, static E4M3)."""
    K1_GROUPS: tl.constexpr = K1 // 32
    H_GROUPS: tl.constexpr = HIDDEN // 32
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    k32 = tl.arange(0, 32)
    n2 = tl.arange(0, N2)
    x_rows = x_ptr + offs_m.to(tl.int64)[:, None] * K1
    acc = tl.zeros((BLOCK_M, N2), dtype=tl.float32)
    for h0 in range(0, HIDDEN, 32):
        hcol = h0 + k32
        hidden = tl.zeros((BLOCK_M, 32), dtype=tl.float32)
        for group in tl.static_range(K1_GROUPS):
            x = tl.load(x_rows + (group * 32 + k32)[None, :], mask=mask_m[:, None], other=0.0)
            w1 = tl.load(w1_ptr + hcol[None, :] * K1 + (group * 32 + k32)[:, None])
            x_scale = tl.exp2(tl.load(x_exponent_ptr + group).to(tl.float32))
            w1_scale = tl.exp2(tl.load(w1_exponent_ptr + hcol * K1_GROUPS + group).to(tl.float32))
            hidden += tl.dot(x, w1) * (x_scale * w1_scale)[None, :]
        hidden = hidden.to(tl.bfloat16).to(tl.float32) + tl.load(b1_ptr + hcol).to(tl.float32)[None, :]
        hidden = 0.5 * hidden * (1.0 + tl.math.erf(hidden * 0.7071067811865476))
        hidden = hidden.to(tl.bfloat16).to(tl.float32)
        exponent = tl.load(hidden_exponent_ptr + h0 // 32).to(tl.float32)
        quantized = to_e4m3(tl.maximum(tl.minimum(hidden * tl.exp2(-exponent), 448.0), -448.0))
        w2 = tl.load(w2_ptr + n2[None, :] * HIDDEN + hcol[:, None])
        w2_scale = tl.exp2(tl.load(w2_exponent_ptr + n2 * H_GROUPS + h0 // 32).to(tl.float32))
        acc += tl.dot(quantized, w2) * (tl.exp2(exponent) * w2_scale)[None, :]
    out_ptrs = out_ptr + offs_m.to(tl.int64)[:, None] * N2 + n2[None, :]
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None])


# K1 = 256, hidden = 1024, N2 = 256 on an L20: 0.044 / 0.078 / 0.265 ms at 2048 / 8192 / 30000 rows, against 0.100 /
# 0.099 / 0.282 ms for mxfp8_linear -> gelu_quantize -> mxfp8_linear (bit-identical output) and 0.22 / 0.70 / 4.4 ms
# for the FP32 reference. block_m = 64 ties at 30000 rows and loses below (0.063 / 0.096 ms); 8 warps is 2x slower.
MLP_MMA_TILE = {"block_m": 32, "num_warps": 4, "num_stages": 1}


def mxfp8_gelu_mlp_mma(
    x: QuantizedTensor, w1: QuantizedWeight, b1: Tensor, hidden_exponent: Tensor, w2: QuantizedWeight
) -> Tensor:
    rows, k1 = x.rows, x.channels
    hidden, n2 = w1.out_features, w2.out_features
    out = torch.empty((rows, n2), device=x.device, dtype=torch.bfloat16)
    tile = MLP_MMA_TILE
    _mxfp8_gelu_mlp_mma_kernel[(triton.cdiv(rows, tile["block_m"]),)](
        x.matrix(),
        x.scale_exponent,
        w1.values,
        w1.scale_exponent,
        b1.float(),
        hidden_exponent,
        w2.values,
        w2.scale_exponent,
        out,
        rows,
        K1=k1,
        HIDDEN=hidden,
        N2=n2,
        BLOCK_M=tile["block_m"],
        num_warps=tile["num_warps"],
        num_stages=tile["num_stages"],
    )
    return out

# -- registrations ---------------------------------------------------------------------------------------

# Static MXFP8 linear for shapes cuBLAS block-scaled MXFP8 cannot take (and pre-Blackwell FP8 GPUs).
@ops.mxfp8_linear.register("triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON, Feature.FP8_E4M3])
def _mxfp8_linear_impl(activation: QuantizedTensor, bias: Tensor | None, weight: QuantizedWeight) -> Tensor:
    return fp8_gemm_bf16(activation, weight, None if bias is None else bias.float())


def _scaled_mm_eligible(a, b_t, a_scale, b_scale, bias=None) -> bool:
    return (
        a.ndim == 2
        and b_t.ndim == 2
        and a.dtype == torch.float8_e4m3fn
        and b_t.dtype == torch.float8_e4m3fn
        and a.shape[1] == b_t.shape[0]
        and a.shape[1] % 32 == 0
        and a.is_contiguous()
        and b_t.t().is_contiguous()  # the weight as stored, [N, K]
        and a_scale.is_contiguous()
        and b_scale.is_contiguous()
    )


# FP8 GPUs without cuBLAS block-scaled MXFP8 (sm_89, sm_90); cuBLAS has priority where it exists.
@ops.mxfp8_scaled_mm.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON, Feature.FP8_E4M3], when=_scaled_mm_eligible
)
def _mxfp8_scaled_mm_impl(a, b_t, a_scale, b_scale, bias=None):
    return mxfp8_scaled_mm(a, b_t, a_scale, b_scale, bias)


# The fused-epilogue Triton GEMM beats cuBLAS ``_int_mm`` + separate dequant passes at every shape.
def _int8_linear_eligible(
    a, weight, a_scale, w_scale, bias, *, relu=False, gelu=False, residual=None, out_dtype=None
) -> bool:
    """The epilogues are exact where they equal the unfused torch ops: ``gelu`` needs a libdevice whose ``erf`` is
    torch's (:mod:`~flashim.backends.triton._libdevice`), ``residual`` a contiguous BF16/FP16 ``[rows, N]``; one activation."""
    dtype = out_dtype if out_dtype is not None else (residual.dtype if residual is not None else torch.bfloat16)
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if gelu and (relu or torch_gelu_libdevice(a.device) is None):
        return False
    return residual is None or (
        residual.dtype == dtype and residual.is_contiguous() and residual.shape == (a.shape[0], weight.shape[0])
    )


@ops.int8_linear.register(
    "triton", device=DeviceSpec("cuda", min_capability=(7, 5)), requires=[Feature.TRITON], priority=1,
    when=_int8_linear_eligible,
)
def _int8_linear_impl(
    a, weight, a_scale, w_scale, bias, *, relu: bool = False, gelu: bool = False, residual=None, out_dtype=None
):
    return int8_gemm_bf16(
        a.contiguous(), weight, a_scale, w_scale, bias, relu=relu, gelu=gelu, residual=residual, out_dtype=out_dtype
    )


def _static_gemm_eligible(a: Tensor, weight: Tensor, a_scale: Tensor, w_scale: Tensor, bias: Tensor | None) -> bool:
    return (
        a.dtype == weight.dtype == torch.int8 and a.ndim == 2 and a.is_contiguous() and weight.is_contiguous()
        and a_scale.numel() == 1 and w_scale.dtype == torch.float32
        and (bias is None or bias.dtype == torch.bfloat16)
    )


def _int8_linear_quantize_eligible(a, weight, a_scale, w_scale, bias, out_scale, out) -> bool:
    return (
        _static_gemm_eligible(a, weight, a_scale, w_scale, bias) and out.dtype == torch.int8
        and out.shape == (a.shape[0], weight.shape[0]) and out.stride(1) == 1 and out_scale.numel() == 1
    )


@ops.int8_linear_quantize.register(
    "triton", device=DeviceSpec("cuda", min_capability=(7, 5)), requires=[Feature.TRITON],
    when=_int8_linear_quantize_eligible,
)
def _int8_linear_quantize_impl(a, weight, a_scale, w_scale, bias, out_scale, out):
    int8_gemm_store(a, weight, a_scale, w_scale, bias, STORE_QUANTIZE, out=out, aux=out_scale)
    return out


def _linear_fp32_small_n_eligible(x: Tensor, weight: Tensor, bias: Tensor) -> bool:
    k = x.shape[-1]
    return (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.shape[0] <= 16
        and weight.shape[1] == k
        and k in (16, 32, 64, 128)
        and x.numel() < 2**31
    )


ops.linear_fp32.register(
    "triton", device=DeviceSpec("cuda"), requires=[Feature.TRITON], when=_linear_fp32_small_n_eligible
)(linear_fp32_small_n)


def _linear_fp32_split_eligible(x: Tensor, weight: Tensor, bias: Tensor) -> bool:
    return (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.shape[0] > 16
        and weight.shape[1] == x.shape[-1]
        and x.shape[-1] % 32 == 0
        and x.numel() < 2**31
    )


# Tensor-core path: exact BF16 input, weight as two BF16 halves (~1e-5 relative error vs FP32).
ops.linear_fp32.register(
    "triton_split", device=DeviceSpec("cuda", min_capability=(8, 0)), requires=[Feature.TRITON],
    when=_linear_fp32_split_eligible,
)(linear_fp32_split)


def _mlp_eligible(x, w1, b1, hidden_exponent, w2) -> bool:
    k1, hidden, n2 = x.channels, w1.out_features, w2.out_features
    return (
        w1.in_features == k1
        and w2.in_features == hidden
        and k1 in (32, 64, 128, 256)
        and n2 in (32, 64, 128, 256)
        and hidden % 64 == 0
    )


@ops.mxfp8_gelu_mlp.register(
    "triton", device=DeviceSpec("cuda", min_capability=(10, 0)), requires=[Feature.TRITON], when=_mlp_eligible
)
def _mxfp8_gelu_mlp_impl(x, w1, b1, hidden_exponent, w2):
    return mxfp8_gelu_mlp(x, w1, b1, hidden_exponent.to(x.device, torch.int8), w2)


# FP8 GPUs without block-scaled MMA (sm_89, sm_90); the narrower registrations around it win where they apply.
@ops.mxfp8_gelu_mlp.register(
    "triton_mma", device=DeviceSpec("cuda"), requires=[Feature.TRITON, Feature.FP8_E4M3], when=_mlp_eligible
)
def _mxfp8_gelu_mlp_mma_impl(x, w1, b1, hidden_exponent, w2):
    return mxfp8_gelu_mlp_mma(x, w1, b1, hidden_exponent.to(x.device, torch.int8), w2)


# Hopper: the three per-op kernels. Their linears run 64-row wgmma tiles, the fused kernel's 32-row tiles mma.sync (see
# ``_is_sm90``; the outputs differ accordingly). H20, K1 = 256, hidden = 1024, N2 = 256 at 2048 / 8192 / 30000 rows:
# 0.073 / 0.098 / 0.308 ms against 0.070 / 0.192 / 0.563 ms for ``triton_mma`` (0.119 / 0.141 / 0.524 ms with 64-row tiles,
# then bit-identical to this chain).
@ops.mxfp8_gelu_mlp.register(
    "triton_chain", device=DeviceSpec("cuda", min_capability=(9, 0), max_capability=(9, 0)),
    requires=[Feature.TRITON, Feature.FP8_E4M3], when=_mlp_eligible,
)
def _mxfp8_gelu_mlp_chain_impl(x, w1, b1, hidden_exponent, w2):
    hidden = fp8_gemm_bf16(x, w1, None)
    activated = gelu_quantize(hidden, hidden_exponent.to(x.device, torch.int8), "none", input_bias=b1)
    return fp8_gemm_bf16(activated, w2, None)


# -- fused dual-input BF16/FP16 GELU MLP (+ optional residual LayerNorm) -------------------------------


@triton.jit
def _cat_gelu_mlp_kernel(
    a_ptr,
    b_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    nw_ptr,
    nb_ptr,
    out_ptr,
    rows,
    eps,
    C: tl.constexpr,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_B1: tl.constexpr,
    HAS_B2: tl.constexpr,
    HAS_NORM: tl.constexpr,
    KEEP_AB: tl.constexpr,
):
    """On-chip ``fc2(GELU(fc1(cat(a, b, -1))))`` (+ optional ``a + LayerNorm(out)``) keeping the GELU hidden
    activation and pre-LayerNorm output in registers (eliminates 4 intermediate DRAM buffers).

    For ``C <= 128`` (``KEEP_AB=True``), ``a`` and ``b`` stay in registers across the ``H`` loop. For larger ``C``
    (e.g. 196 -> ``BLOCK_C=256``), the first projection loops over ``BLOCK_K=64`` chunks so shared memory stays well
    under the 101 KB hardware limit while ``a``/``b`` hit L1 cache."""
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    mc = mask_m[:, None] & mask_c[None, :]
    row_base = offs_m.to(tl.int64)[:, None] * C

    if KEEP_AB:
        a = tl.load(a_ptr + row_base + offs_c[None, :], mask=mc, other=0.0)
        b = tl.load(b_ptr + row_base + offs_c[None, :], mask=mc, other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    h_ar = tl.arange(0, BLOCK_H)
    k_ar = tl.arange(0, BLOCK_K)
    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + h_ar
        mask_h = offs_h < H
        if KEEP_AB:
            w1_base = offs_h[None, :].to(tl.int64) * (2 * C) + offs_c[:, None]
            w1a = tl.load(w1_ptr + w1_base, mask=mask_c[:, None] & mask_h[None, :], other=0.0)
            w1b = tl.load(w1_ptr + w1_base + C, mask=mask_c[:, None] & mask_h[None, :], other=0.0)
            h = tl.dot(a, w1a)
            h = tl.dot(b, w1b, h)
        else:
            h = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
            for k0 in tl.static_range(0, C, BLOCK_K):
                offs_k = k0 + k_ar
                mask_k = offs_k < C
                mk = mask_m[:, None] & mask_k[None, :]
                ak = tl.load(a_ptr + row_base + offs_k[None, :], mask=mk, other=0.0)
                w1a = tl.load(
                    w1_ptr + offs_h[None, :].to(tl.int64) * (2 * C) + offs_k[:, None],
                    mask=mask_k[:, None] & mask_h[None, :],
                    other=0.0,
                )
                h = tl.dot(ak, w1a, h)
                bk = tl.load(b_ptr + row_base + offs_k[None, :], mask=mk, other=0.0)
                w1b = tl.load(
                    w1_ptr + offs_h[None, :].to(tl.int64) * (2 * C) + C + offs_k[:, None],
                    mask=mask_k[:, None] & mask_h[None, :],
                    other=0.0,
                )
                h = tl.dot(bk, w1b, h)
        if HAS_B1:
            b1 = tl.load(b1_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            h = h + b1[None, :]
        h = h.to(out_ptr.dtype.element_ty).to(tl.float32)
        h = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))
        h = h.to(out_ptr.dtype.element_ty)
        w2 = tl.load(
            w2_ptr + offs_c[None, :].to(tl.int64) * H + offs_h[:, None],
            mask=mask_h[:, None] & mask_c[None, :],
            other=0.0,
        )
        acc = tl.dot(h, w2, acc)

    if HAS_B2:
        b2 = tl.load(b2_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc = acc + b2[None, :]

    if HAS_NORM:
        acc = tl.where(mask_c[None, :], acc.to(out_ptr.dtype.element_ty).to(tl.float32), 0.0)
        mean = tl.sum(acc, axis=1) / C
        diff = tl.where(mask_c[None, :], acc - mean[:, None], 0.0)
        var = tl.sum(diff * diff, axis=1) / C
        rstd = tl.rsqrt(var + eps)
        nw = tl.load(nw_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        nb = tl.load(nb_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        normed = ((diff * rstd[:, None]) * nw[None, :] + nb[None, :]).to(out_ptr.dtype.element_ty)
        if KEEP_AB:
            res = a
        else:
            res = tl.load(a_ptr + row_base + offs_c[None, :], mask=mc, other=0.0)
        y = (res.to(tl.float32) + normed.to(tl.float32)).to(out_ptr.dtype.element_ty)
    else:
        y = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row_base + offs_c[None, :], y, mask=mc)


def cat_gelu_mlp(
    a: Tensor,
    b: Tensor,
    w1: Tensor,
    b1: Tensor | None,
    w2: Tensor,
    b2: Tensor | None,
    norm_weight: Tensor | None = None,
    norm_bias: Tensor | None = None,
    eps: float = 1e-5,
    *,
    block_m: int | None = None,
    block_h: int | None = None,
    block_k: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> Tensor:
    c = a.shape[-1]
    h = w1.shape[0]
    rows = a.numel() // c
    if rows == 0:
        return torch.empty_like(a)
    a_c = a.contiguous()
    b_c = b.contiguous()
    w1_c = w1.contiguous()
    w2_c = w2.contiguous()
    out = torch.empty_like(a_c)
    block_c = max(16, triton.next_power_of_2(c))
    keep_ab = block_c <= 128
    # Measured on RTX 5070 Ti (sm_120):
    # - [123050, 128->256->128]+LN (ref 1.014 ms): (128, 64, 128, 8w, 1s) = 0.401 ms (2.53x),
    #   beating (64, 128, 8w, 1s) 0.437 ms, (64, 64, 8w, 2s) 0.446 ms, (64, 64, 4w, 1s) 0.548 ms.
    # - [44298, 196->392->196]+LN (ref 0.670 ms): (64, 32, 64, 4w, 1s) = 0.539 ms (1.24x),
    #   beating (32, 32, 4w, 2s) 0.560 ms, (32, 64, 4w, 1s) 0.590 ms; (64, 64) overflows 101 KB SMEM.
    bm = (128 if keep_ab else 64) if block_m is None else block_m
    bh = (64 if keep_ab else 32) if block_h is None else block_h
    bk = (block_c if keep_ab else 64) if block_k is None else block_k
    nw = (8 if keep_ab else 4) if num_warps is None else num_warps
    ns = 1 if num_stages is None else num_stages
    _cat_gelu_mlp_kernel[(triton.cdiv(rows, bm),)](
        a_c,
        b_c,
        w1_c,
        b1 if b1 is not None else out,
        w2_c,
        b2 if b2 is not None else out,
        norm_weight if norm_weight is not None else out,
        norm_bias if norm_bias is not None else out,
        out,
        rows,
        eps,
        C=c,
        H=h,
        BLOCK_M=bm,
        BLOCK_C=block_c,
        BLOCK_H=bh,
        BLOCK_K=bk,
        HAS_B1=b1 is not None,
        HAS_B2=b2 is not None,
        HAS_NORM=norm_weight is not None,
        KEEP_AB=keep_ab,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def _cat_gelu_mlp_eligible(
    a: Tensor,
    b: Tensor,
    w1: Tensor,
    b1: Tensor | None,
    w2: Tensor,
    b2: Tensor | None,
    norm_weight: Tensor | None = None,
    norm_bias: Tensor | None = None,
    eps: float = 1e-5,
) -> bool:
    if torch.is_grad_enabled() or a.dtype not in (torch.bfloat16, torch.float16):
        return False
    c = a.shape[-1]
    h = w1.shape[0]
    if b.shape != a.shape or b.dtype != a.dtype or w1.dtype != a.dtype or w2.dtype != a.dtype:
        return False
    if w1.shape != (h, 2 * c) or w2.shape != (c, h) or c > 256 or h > 1024:
        return False
    if b1 is not None and (b1.shape != (h,) or b1.dtype != a.dtype):
        return False
    if b2 is not None and (b2.shape != (c,) or b2.dtype != a.dtype):
        return False
    if (norm_weight is None) != (norm_bias is None):
        return False
    return norm_weight is None or (norm_weight.dtype == a.dtype and norm_bias.dtype == a.dtype)


ops.cat_gelu_mlp.register(
    "triton", device=DeviceSpec("cuda", min_capability=(8, 0)), requires=[Feature.TRITON], when=_cat_gelu_mlp_eligible
)(cat_gelu_mlp)
