"""Convolution kernels in CUDA C++: the single-output-channel stencil (``csrc/conv.cu``) and the depthwise 5x5 blocks
(``csrc/depthwise.cu``, the end of this file).

Single-output-channel KxK convolution (``csrc/conv.cu``).

Register-blocked FP32 stencil: 8 x 4 outputs per thread from cp.async-staged input tiles widened in registers, all
channels' weights in shared memory. DISK's 80 -> 1 5x5 head at 1200x1600 (bf16 NCHW): 7.04 -> 1.80 ms on Thor
(sm_110), 1.42 -> 0.62 ms on an L20 (sm_89) vs the Triton stencil (``backends/triton/conv.py``), the same FP32
accumulation (max rel 2e-6 vs float64). 3x3: 3.10 -> 1.32 ms on Thor, a tie on the L20; 1x1 is left to Triton.

Depthwise 5x5 (``csrc/depthwise.cu``), bit-identical to the Triton kernels (``torch.equal`` on every tile, DeDoDe's real
shapes and ragged ones; ``tests/ops/test_depthwise_cuda.py``), registered for sm_89 / sm_90 only (the architectures
measured; compiled, not run, for sm_80 / 86 / 87 / 100 / 120):

- ``depthwise5x5_relu_int8``, the INT8 producer of a packed 1x1 (any ``C % 64 == 0``), in situ per call (CUDA-graph
  replay, DeDoDe at 1200 px, 512 x 112 x 150): L20 0.053 ms (Triton) -> 0.021, H20 0.083 (TileLang) -> 0.031; it also
  covers the 256 / 768-channel blocks that had no kernel on the L20.
- ``depthwise5x5_relu_pointwise``, the fused BF16 block (``C`` in 32 / 64 / 128): ``mma.sync`` m16n8k16 started from the
  bias, as Triton lowers ``dot + bias``. L20 6.8 -> 6.1 ms and H20 9.5 -> 5.6 ms per DeDoDe extract (the L20 is
  DRAM-bound on the full-resolution blocks).
"""

from __future__ import annotations

import ctypes

import torch
from torch import Tensor

from flashim import ops
from flashim.backends.cuda import load
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature, platform_for

_DTYPES = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
MAX_CHANNELS = 256


def _library() -> ctypes.CDLL | None:
    library = load("conv")
    if library is not None and not getattr(library, "_flashim_ready", False):
        library.launch_conv_single_output.argtypes = (
            [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6 + [ctypes.c_longlong] * 4 + [ctypes.c_void_p]
        )
        library.launch_conv_single_output.restype = ctypes.c_int
        library._flashim_ready = True
    return library


@torch.compiler.assume_constant_result  # a process constant: keeps dispatch traceable under torch.compile
def _available() -> bool:
    return _library() is not None


@torch.library.custom_op("flashim::conv2d_single_output_cuda", mutates_args=())
def conv2d_single_output(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """``x``: ``[B, C, H, W]`` with unit width stride and 16-byte multiples as the other strides; ``weight``: ``[1, C, k, k]`` ->
    ``[B, 1, H, W]`` FP32."""
    if x.data_ptr() % 16:  # a view at an unaligned offset (not traceable in ``when``): an aligned copy
        x = x.clone()
    batch, channels, height, width = x.shape
    out = torch.empty(batch, 1, height, width, device=x.device, dtype=torch.float32)
    w = weight.float().contiguous()
    b = bias.float().contiguous() if bias is not None else None
    code = _library().launch_conv_single_output(
        x.data_ptr(), w.data_ptr(), None if b is None else b.data_ptr(), out.data_ptr(), _DTYPES[x.dtype],
        weight.shape[-1], batch, channels, height, width, *x.stride(), torch.cuda.current_stream(x.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"conv2d_single_output launch failed (code {code}) for {tuple(x.shape)} {x.stride()}")
    return out


@conv2d_single_output.register_fake
def _(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    return x.new_empty(x.shape[0], 1, x.shape[2], x.shape[3], dtype=torch.float32)


def _eligible(x: Tensor, weight: Tensor, bias: Tensor | None) -> bool:
    if x.ndim != 4 or x.dtype not in _DTYPES or weight.shape[0] != 1 or weight.shape[1] != x.shape[1]:
        return False
    size = x.element_size()
    return (
        weight.shape[-1] == weight.shape[-2]
        and weight.shape[-1] in (3, 5)
        and x.shape[1] <= MAX_CHANNELS
        and x.stride(3) == 1
        and all(s * size % 16 == 0 for s in x.stride()[:3])
        and _available()  # nvcc build (once, cached); a failed build falls through to the next impl
    )


@ops.conv2d_single_output.register(
    "cuda", device=DeviceSpec("cuda", min_capability=(8, 0)),  # cp.async
    requires=[Feature.NVCC], priority=1, when=_eligible,
)
def _conv2d_single_output_impl(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    return conv2d_single_output(x, weight, bias)


# -- depthwise 5x5 kernels (``csrc/depthwise.cu``) --------------------------------------------------------------

#: ``(COLS, TH, CY)`` of the INT8 producer per capability, from in-situ tile sweeps (CUDA-graph replay, L2 warm) on
#: DeDoDe's real shapes at 1200 px (512 x 112 x 150, 256 x 224 x 300, 768 x 64 x 84, and the odd-width dedode-g ones),
#: 54 tiles: all bit-identical to Triton; (4, 8) won on both GPUs, ``CY`` (column groups per CTA) 2 on the L20 and 1 on
#: the H20, within 1% of CY 4 (the tile LoMa's prototype used).
PRODUCER_TILE = {(8, 9): (4, 8, 2), (9, 0): (4, 8, 1), (12, 0): (4, 8, 2)}
#: ``(COLS, TH, NG)`` of the fused BF16 block per capability and channel count (same sweeps, 5 tiles x 2 occupancy caps,
#: all bit-identical to Triton). The L20 is DRAM-bound on the full-resolution 32 / 64-channel blocks (every tile within
#: 3% of the best, ~10% over Triton there); one tile for every channel count is within 0.3% of the per-shape best.
#: sm_120 (RTX 5070 Ti): 1.17-1.29x vs Triton on 32-ch (RoMaV2/DeDoDe), 1.52x on 64-ch, 1.39x on 128-ch;
#: producer 2.3-3.7x over TileLang and 2.1-2.8x over Triton, bit-identical.
DWPW_TILE = {
    (8, 9): {32: (4, 4, 4), 64: (4, 4, 4), 128: (4, 4, 4)},
    (9, 0): {32: (4, 8, 4), 64: (4, 8, 4), 128: (4, 8, 8)},
    (12, 0): {32: (4, 4, 4), 64: (4, 4, 4), 128: (4, 8, 8)},
}
_MEASURED_CAPABILITIES = ((8, 9), (9, 0), (12, 0))
_DWPW_CHANNELS = (32, 64, 128)

#: Hopper ``sm_90`` fused Two-Stage CTA INT8 depthwise-quantize-pointwise channel table (``csrc/depthwise_sm90.cu``):
#: ``C = 128`` (TH=16, PX=16, M=256, preloaded B in regs) beats ``dypw_kernel`` by 1.57-1.70x on H800
#: (2x128x640x640: 0.548 -> 0.323 ms, 2x128x400x400: 0.218 -> 0.138 ms, bit-identical to composite reference);
#: ``C = 192`` (TH=32, PX=8, M=256, BN=96) beats composite by 1.11x (0.278 -> 0.251 ms). ``C = 512`` stays on
#: the composite reference (producer + int8_linear = 0.421 ms vs 0.529 ms fused).
DWPWQ_TILE: dict[tuple[int, int], dict[int, tuple[int, int, int]]] = {(9, 0): {128: (4, 16, 4), 192: (4, 32, 2)}}
# Hopper ``sm_90`` fused MXFP8 depthwise-pointwise channel table (``csrc/depthwise_sm90.cu``):
# Measured on H800 vs composite (``depthwise5x5_relu_mxfp8`` CUDA + ``mxfp8_scaled_mm`` ``triton_bf16_sm90``):
#   C = 128: 0.535 vs 0.686 ms (2x128x640x640, 1.28x), 0.232 vs 0.305 ms (2x128x400x400, 1.32x) -> fused wins.
#   C = 192: 0.457 vs 0.492 ms (2x192x432x432, 1.08x) -> fused wins.
#   C = 512: 1.051 vs 0.699 ms (2x512x320x320, 0.67x), 0.466 vs 0.319 ms (2x512x200x200, 0.69x) -> composite wins
#   (W1 BF16 dequant + cuBLAS GEMM is 1.46-1.50x faster at C = 512), so C = 512 stays on the composite reference.
_SM90_DWPW_MXFP8_CHANNELS = (128, 192)
_SM90_DWPW_MXFP8_TH = {128: 16, 192: 32}
_GRID_LIMIT = 65535


def _depthwise_library() -> ctypes.CDLL | None:
    library = load("depthwise")
    if library is not None and not getattr(library, "_flashim_ready", False):
        library.launch_dw5x5_relu_int8.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        library.launch_dw5x5_relu_int8.restype = ctypes.c_int
        library.launch_dwpw.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        library.launch_dwpw.restype = ctypes.c_int
        library.launch_dypw.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        library.launch_dypw.restype = ctypes.c_int
        library._flashim_ready = True
    return library


@torch.compiler.assume_constant_result
def _depthwise_available() -> bool:
    return _depthwise_library() is not None


def _depthwise_sm90_library() -> ctypes.CDLL | None:
    library = load("depthwise_sm90")
    if library is not None and not getattr(library, "_flashim_ready", False):
        library.launch_dw5x5_relu_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        library.launch_dw5x5_relu_bf16.restype = ctypes.c_int
        library.launch_dw5x5_relu_mxfp8.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        library.launch_dw5x5_relu_mxfp8.restype = ctypes.c_int
        library.launch_dwpw_mxfp8_sm90.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        library.launch_dwpw_mxfp8_sm90.restype = ctypes.c_int
        library.launch_dwpw_int8_sm90.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        library.launch_dwpw_int8_sm90.restype = ctypes.c_int
        library._flashim_ready = True
    return library


@torch.compiler.assume_constant_result
def _depthwise_sm90_available() -> bool:
    return _depthwise_sm90_library() is not None


def _sm90_cy(width: int) -> int:
    """Column groups per CTA for sm_90 depthwise producers (measured on H800 across roma/romav2 shapes)."""
    return 4 if width >= 320 else (2 if width >= 128 else 1)


def launch_depthwise5x5_relu_int8(value: Tensor, weight: Tensor, bias: Tensor, scale: Tensor, tile: tuple[int, int, int]) -> Tensor:
    """The producer kernel with an explicit ``(COLS, TH, CY)`` tile (sweeps and tests; dispatch uses ``PRODUCER_TILE``)."""
    batch, channels, height, width = value.shape
    out = torch.empty((batch * height * width, channels), device=value.device, dtype=torch.int8)
    code = _depthwise_library().launch_dw5x5_relu_int8(
        value.data_ptr(), weight.data_ptr(), bias.data_ptr(), scale.data_ptr(), out.data_ptr(), batch, height, width,
        channels, *tile, torch.cuda.current_stream(value.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"depthwise5x5_relu_int8 launch failed (code {code}) for {tuple(value.shape)} tile {tile}")
    return out


@torch.library.custom_op("flashim::depthwise5x5_relu_int8_cuda", mutates_args=())
def _depthwise5x5_relu_int8(value: Tensor, weight: Tensor, bias: Tensor, scale: Tensor) -> Tensor:
    if value.data_ptr() % 4:  # bf16x2 loads: a view at an odd element offset (not traceable in ``when``)
        value = value.clone(memory_format=torch.channels_last)
    if weight.data_ptr() % 4:
        weight = weight.clone()
    tile = PRODUCER_TILE[torch.cuda.get_device_capability(value.device)]
    return launch_depthwise5x5_relu_int8(value, weight, bias, scale.reshape(1), tile)


@_depthwise5x5_relu_int8.register_fake
def _(value: Tensor, weight: Tensor, bias: Tensor, scale: Tensor) -> Tensor:
    batch, channels, height, width = value.shape
    return value.new_empty((batch * height * width, channels), dtype=torch.int8)


def _producer_eligible(value: Tensor, weight: Tensor, bias: Tensor, scale: Tensor) -> bool:
    if value.ndim != 4 or value.dtype != torch.bfloat16 or value.shape[1] % 64:
        return False
    if platform_for(value.device).capability not in _MEASURED_CAPABILITIES:
        return False
    batch, channels, height, _ = value.shape
    return (
        value.is_contiguous(memory_format=torch.channels_last)
        and tuple(weight.shape) == (25, channels) and weight.dtype == torch.bfloat16 and weight.is_contiguous()
        and tuple(bias.shape) == (channels,) and bias.dtype == torch.float32 and bias.is_contiguous()
        and scale.dtype == torch.float32 and scale.numel() == 1
        and batch * -(-height // 4) <= _GRID_LIMIT
        and _depthwise_available()  # nvcc build (once, cached); a failed build falls through to the next impl
    )


def _dwpw_eligible(value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_bias: Tensor) -> bool:
    if value.ndim != 4 or value.dtype != torch.bfloat16 or value.shape[1] not in _DWPW_CHANNELS:
        return False
    if platform_for(value.device).capability not in _MEASURED_CAPABILITIES:
        return False
    batch, channels, height, _ = value.shape
    return (
        value.is_contiguous(memory_format=torch.channels_last)
        and tuple(dw_weight.shape) == (25, channels) and dw_weight.dtype == torch.bfloat16 and dw_weight.is_contiguous()
        and tuple(dw_bias.shape) == (channels,) and dw_bias.dtype == torch.bfloat16 and dw_bias.is_contiguous()
        and tuple(pw_weight.shape) == (channels, channels) and pw_weight.dtype == torch.bfloat16
        and pw_weight.is_contiguous()
        and tuple(pw_bias.shape) == (channels,) and pw_bias.dtype == torch.bfloat16 and pw_bias.is_contiguous()
        and batch * -(-height // 4) <= _GRID_LIMIT
        and _depthwise_available()
    )


def launch_depthwise5x5_relu_pointwise(
    value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_bias: Tensor, tile: tuple[int, int, int]
) -> Tensor:
    """The fused block kernel with an explicit ``(COLS, TH, NG)`` tile: BF16 ``[B, H, W, C]``."""
    batch, channels, height, width = value.shape
    out = torch.empty((batch, height, width, channels), device=value.device, dtype=torch.bfloat16)
    cols, th, ng = tile
    code = _depthwise_library().launch_dwpw(
        value.data_ptr(), dw_weight.data_ptr(), dw_bias.data_ptr(), pw_weight.data_ptr(), pw_bias.data_ptr(),
        out.data_ptr(), batch, height, width, channels, cols, th, ng,
        torch.cuda.current_stream(value.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"depthwise5x5_relu_pointwise launch failed (code {code}) for {tuple(value.shape)} tile {tile}")
    return out


@torch.library.custom_op("flashim::depthwise5x5_relu_pointwise_cuda", mutates_args=())
def _depthwise5x5_relu_pointwise(
    value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_bias: Tensor
) -> Tensor:
    if value.data_ptr() % 4:
        value = value.clone(memory_format=torch.channels_last)
    if dw_weight.data_ptr() % 4 or pw_weight.data_ptr() % 4:
        dw_weight, pw_weight = dw_weight.clone(), pw_weight.clone()
    return launch_depthwise5x5_relu_pointwise(value, dw_weight, dw_bias, pw_weight, pw_bias, DWPW_TILE[torch.cuda.get_device_capability(value.device)][value.shape[1]])


@_depthwise5x5_relu_pointwise.register_fake
def _(value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_bias: Tensor) -> Tensor:
    batch, channels, height, width = value.shape
    return value.new_empty((batch, height, width, channels), dtype=torch.bfloat16)


# sm_89 (L20), sm_90 (H20), and sm_120 (RTX 5070 Ti): the architectures this was measured on (checked explicitly
# via _MEASURED_CAPABILITIES in _producer_eligible / _dwpw_eligible so unmeasured sm_100/sm_110 keep their fallback).
_MEASURED = DeviceSpec("cuda", min_capability=(8, 9), max_capability=(12, 0))


@ops.depthwise5x5_relu_int8.register("cuda", device=_MEASURED, requires=[Feature.NVCC], priority=2, when=_producer_eligible)
def _depthwise5x5_relu_int8_impl(value: Tensor, weight: Tensor, bias: Tensor, scale: Tensor) -> Tensor:
    return _depthwise5x5_relu_int8(value, weight, bias, scale)


@ops.depthwise5x5_relu_pointwise.register(
    "cuda", device=_MEASURED, requires=[Feature.NVCC, Feature.MMA_SYNC], priority=1, when=_dwpw_eligible
)
def _depthwise5x5_relu_pointwise_impl(
    value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_bias: Tensor
) -> Tensor:
    return _depthwise5x5_relu_pointwise(value, dw_weight, dw_bias, pw_weight, pw_bias).permute(0, 3, 1, 2)


# -- fused depthwise + quantize + pointwise (``csrc/depthwise.cu``, registered for sm_90 only) ---------------------

# sm_90 and the 128-channel blocks of ``DWPWQ_TILE`` only (see ``depthwise.cu``); the predicates stay in Python so
# ``torch.compile`` can trace them.
_HOPPER = DeviceSpec("cuda", min_capability=(9, 0), max_capability=(9, 0))


def launch_dypw(
    value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_wscale: Tensor, pw_bias: Tensor,
    scale: Tensor, tile: tuple[int, int, int],
) -> Tensor:
    """The fused INT8 depthwise-quantize-pointwise block with an explicit ``(COLS, TH, NG)`` tile: BF16
    ``[B, H, W, C]``; ``pw_weight`` ``[C_out, C_in]`` with per-output-channel ``pw_wscale`` and the static ``scale``."""
    batch, channels, height, width = value.shape
    out = torch.empty((batch, height, width, channels), device=value.device, dtype=torch.bfloat16)
    code = _depthwise_library().launch_dypw(
        value.data_ptr(), dw_weight.data_ptr(), dw_bias.data_ptr(), pw_weight.data_ptr(), pw_wscale.data_ptr(),
        pw_bias.data_ptr(), scale.data_ptr(), out.data_ptr(), batch, height, width, channels, *tile,
        torch.cuda.current_stream(value.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(
            f"depthwise5x5_relu_pointwise_int8 launch failed (code {code}) for {tuple(value.shape)} tile {tile}"
        )
    return out


@torch.library.custom_op("flashim::dwpw_int8_cuda", mutates_args=())
def _dwpw_int8(
    value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_wscale: Tensor, pw_bias: Tensor,
    scale: Tensor,
) -> Tensor:
    if value.data_ptr() % 4:
        value = value.clone(memory_format=torch.channels_last)
    if dw_weight.data_ptr() % 4 or pw_weight.data_ptr() % 4:
        dw_weight, pw_weight = dw_weight.clone(), pw_weight.clone()
    batch, channels, height, width = value.shape
    out = torch.empty((batch, height, width, channels), device=value.device, dtype=torch.bfloat16)
    code = _depthwise_sm90_library().launch_dwpw_int8_sm90(
        value.data_ptr(), dw_weight.data_ptr(), dw_bias.data_ptr(), pw_weight.data_ptr(), pw_wscale.data_ptr(),
        pw_bias.data_ptr(), scale.reshape(1).data_ptr(), out.data_ptr(), batch, height, width, channels, 0,
        torch.cuda.current_stream(value.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"dwpw_int8_sm90 launch failed (code {code}) for {tuple(value.shape)}")
    return out.permute(0, 3, 1, 2)


@_dwpw_int8.register_fake
def _(value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_wscale: Tensor, pw_bias: Tensor,
      scale: Tensor) -> Tensor:
    batch, channels, height, width = value.shape  # the kernel writes [B, H, W, C]; the wrapper returns it channels-first
    return value.new_empty((batch, height, width, channels), dtype=torch.bfloat16).permute(0, 3, 1, 2)


def _dypw_blocked(value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_bias: Tensor,
                  scale: Tensor) -> tuple[int, int, int] | None:
    """The tile for these operands, or ``None`` (dtype, shapes, layout, the grid.y limit, an available build)."""
    capability = platform_for(value.device).capability
    tile = DWPWQ_TILE.get(capability, {}).get(value.shape[1] if value.ndim == 4 else 0)
    channels = value.shape[1] if value.ndim == 4 else 0
    if tile is None or value.dtype != torch.bfloat16 or not value.is_contiguous(memory_format=torch.channels_last):
        return None
    if not (
        dw_weight.dtype == torch.bfloat16 and dw_weight.is_contiguous() and tuple(dw_weight.shape) == (25, channels)
        and dw_bias.dtype == torch.float32 and dw_bias.is_contiguous() and tuple(dw_bias.shape) == (channels,)
        and pw_weight.is_contiguous() and tuple(pw_weight.shape) == (channels, channels)
        and pw_bias.dtype == torch.bfloat16 and pw_bias.is_contiguous() and tuple(pw_bias.shape) == (channels,)
        and scale.dtype == torch.float32 and scale.numel() == 1
        and _depthwise_sm90_available()  # nvcc build (once, cached); a failed build falls through to the next impl
    ):
        return None
    batch, _, height, _ = value.shape
    return tile if batch * -(-height // tile[1]) <= _GRID_LIMIT else None


def _dwpw_int8_eligible(value, dw_weight, dw_bias, pw_weight, pw_wscale, pw_bias, scale) -> bool:
    return (
        pw_weight.dtype == torch.int8
        and pw_wscale.dtype == torch.float32 and pw_wscale.is_contiguous()
        and tuple(pw_wscale.shape) == (value.shape[1],)
        and _dypw_blocked(value, dw_weight, dw_bias, pw_weight, pw_bias, scale) is not None
    )


# The fused block keeps the quantized hidden tile in shared memory (the producer and the pointwise GEMM in one launch,
# ``-arch`` plain sm_90: plain INT8 ``mma.sync``, ldmatrix) and is bit-identical to the composite reference:
# INT8 accumulation is exact, and the epilogue reproduces the Triton epilogue's single ``fma(acc, a_scale * w_scale,
# bias)`` rounding, avoiding the double rounding of a separate ``acc * scale + bias``.
@ops.depthwise5x5_relu_pointwise_int8.register(
    "cuda", device=_HOPPER, requires=[Feature.NVCC, Feature.MMA_SYNC], priority=1, when=_dwpw_int8_eligible,
)
def _dwpw_int8_impl(value, dw_weight, dw_bias, pw_weight, pw_wscale, pw_bias, scale) -> Tensor:
    return _dwpw_int8(value, dw_weight, dw_bias, pw_weight, pw_wscale, pw_bias, scale)


# On sm_120 the CUDA depthwise producer + Triton INT8 GEMM beats triton_fused on RoMaV2's 128-ch stride-2 blocks
# (2x128x400x400: 0.344 -> 0.304 ms, 2x128x512x512: 0.547 -> 0.505 ms; RoMaV2 int8 -4.2 ms, bit-identical).
@ops.depthwise5x5_relu_pointwise_int8.register(
    "cuda_composite",
    device=DeviceSpec("cuda", min_capability=(12, 0), max_capability=(12, 0)),
    requires=[Feature.NVCC, Feature.TRITON],
    priority=1,
    when=lambda value, dw_weight, dw_bias, pw_weight, pw_wscale, pw_bias, scale: _producer_eligible(
        value, dw_weight, dw_bias, scale
    ),
)
def _depthwise5x5_relu_pointwise_int8_cuda(
    value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_wscale: Tensor, pw_bias: Tensor,
    scale: Tensor,
) -> Tensor:
    batch, channels, height, width = value.shape
    quantized = ops.depthwise5x5_relu_int8(value, dw_weight, dw_bias, scale)
    out = ops.int8_linear(quantized, pw_weight, scale, pw_wscale, pw_bias)
    return out.reshape(batch, height, width, channels).permute(0, 3, 1, 2)


# -- Hopper sm_90 depthwise 5x5 BF16 / MXFP8 producers and fused MXFP8 block (``csrc/depthwise_sm90.cu``) --------


@torch.library.custom_op("flashim::depthwise5x5_relu_cuda", mutates_args=())
def _depthwise5x5_relu(value: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    if value.data_ptr() % 4:
        value = value.clone(memory_format=torch.channels_last)
    if weight.data_ptr() % 4:
        weight = weight.clone()
    batch, channels, height, width = value.shape
    out = torch.empty((batch, height, width, channels), device=value.device, dtype=torch.bfloat16)
    code = _depthwise_sm90_library().launch_dw5x5_relu_bf16(
        value.data_ptr(), weight.data_ptr(), bias.data_ptr(), out.data_ptr(),
        batch, height, width, channels, 4, 8, _sm90_cy(width),
        torch.cuda.current_stream(value.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"depthwise5x5_relu_cuda launch failed (code {code}) for {tuple(value.shape)}")
    return out


@_depthwise5x5_relu.register_fake
def _(value: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    batch, channels, height, width = value.shape
    return value.new_empty((batch, height, width, channels), dtype=torch.bfloat16)


def _dw_bf16_sm90_eligible(value: Tensor, weight: Tensor, bias: Tensor) -> bool:
    if value.ndim != 4 or value.dtype != torch.bfloat16 or value.shape[1] % 64:
        return False
    batch, channels, height, _ = value.shape
    return (
        value.is_contiguous(memory_format=torch.channels_last)
        and tuple(weight.shape) == (25, channels) and weight.dtype == torch.bfloat16 and weight.is_contiguous()
        and tuple(bias.shape) == (channels,) and bias.dtype == torch.float32 and bias.is_contiguous()
        and batch * -(-height // 8) <= _GRID_LIMIT
        and _depthwise_sm90_available()
    )


@ops.depthwise5x5_relu.register(
    "cuda", device=_HOPPER, requires=[Feature.NVCC], priority=1, when=_dw_bf16_sm90_eligible,
)
def _depthwise5x5_relu_impl(value: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    return _depthwise5x5_relu(value, weight, bias)


@torch.library.custom_op("flashim::depthwise5x5_relu_mxfp8_cuda", mutates_args=())
def _depthwise5x5_relu_mxfp8(value: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
    if value.data_ptr() % 4:
        value = value.clone(memory_format=torch.channels_last)
    if weight.data_ptr() % 4:
        weight = weight.clone()
    batch, channels, height, width = value.shape
    rows = batch * height * width
    scale_tiles = (channels // 32 + 3) // 4
    padded_rows = (rows + 127) // 128 * 128
    quantized = torch.empty((rows, channels), device=value.device, dtype=torch.float8_e4m3fn)
    scale_bits = torch.zeros(padded_rows * scale_tiles * 4, device=value.device, dtype=torch.uint8)
    code = _depthwise_sm90_library().launch_dw5x5_relu_mxfp8(
        value.data_ptr(), weight.data_ptr(), bias.data_ptr(), quantized.data_ptr(), scale_bits.data_ptr(),
        batch, height, width, channels, 4, 8, _sm90_cy(width),
        torch.cuda.current_stream(value.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"depthwise5x5_relu_mxfp8_cuda launch failed (code {code}) for {tuple(value.shape)}")
    return quantized, scale_bits.view(torch.float8_e8m0fnu)


@_depthwise5x5_relu_mxfp8.register_fake
def _(value: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
    batch, channels, height, width = value.shape
    rows = batch * height * width
    scale_tiles = (channels // 32 + 3) // 4
    padded_rows = (rows + 127) // 128 * 128
    return (
        value.new_empty((rows, channels), dtype=torch.float8_e4m3fn),
        value.new_empty((padded_rows * scale_tiles * 4,), dtype=torch.float8_e8m0fnu),
    )


@ops.depthwise5x5_relu_mxfp8.register(
    "cuda", device=_HOPPER, requires=[Feature.NVCC, Feature.FP8_E4M3], priority=2, when=_dw_bf16_sm90_eligible,
)
def _depthwise5x5_relu_mxfp8_impl(value: Tensor, weight: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
    return _depthwise5x5_relu_mxfp8(value, weight, bias)


@torch.library.custom_op("flashim::dwpw_mxfp8_cuda", mutates_args=())
def _dwpw_mxfp8(
    value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_scale_u8: Tensor, pw_bias: Tensor
) -> Tensor:
    if value.data_ptr() % 4:
        value = value.clone(memory_format=torch.channels_last)
    if dw_weight.data_ptr() % 4 or pw_weight.data_ptr() % 4:
        dw_weight, pw_weight = dw_weight.clone(), pw_weight.clone()
    batch, channels, height, width = value.shape
    out = torch.empty((batch, height, width, channels), device=value.device, dtype=torch.bfloat16)
    code = _depthwise_sm90_library().launch_dwpw_mxfp8_sm90(
        value.data_ptr(), dw_weight.data_ptr(), dw_bias.data_ptr(), pw_weight.data_ptr(), pw_scale_u8.data_ptr(),
        pw_bias.data_ptr(), out.data_ptr(), batch, height, width, channels, 0,
        torch.cuda.current_stream(value.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"dwpw_mxfp8_sm90 launch failed (code {code}) for {tuple(value.shape)}")
    return out.permute(0, 3, 1, 2)


@_dwpw_mxfp8.register_fake
def _(
    value: Tensor, dw_weight: Tensor, dw_bias: Tensor, pw_weight: Tensor, pw_scale_u8: Tensor, pw_bias: Tensor
) -> Tensor:
    batch, channels, height, width = value.shape
    return value.new_empty((batch, height, width, channels), dtype=torch.bfloat16).permute(0, 3, 1, 2)


def _dwpw_mxfp8_sm90_eligible(
    value, dw_weight, dw_bias, pw_weight, pw_scale_swizzled, pw_scale_u8, pw_bias
) -> bool:
    if value.ndim != 4 or value.dtype != torch.bfloat16 or value.shape[1] not in _SM90_DWPW_MXFP8_CHANNELS:
        return False
    batch, channels, height, _ = value.shape
    th = _SM90_DWPW_MXFP8_TH[channels]
    return (
        value.is_contiguous(memory_format=torch.channels_last)
        and dw_weight.dtype == torch.bfloat16 and dw_weight.is_contiguous() and tuple(dw_weight.shape) == (25, channels)
        and dw_bias.dtype == torch.float32 and dw_bias.is_contiguous() and tuple(dw_bias.shape) == (channels,)
        and pw_weight.dtype == torch.float8_e4m3fn and pw_weight.is_contiguous()
        and tuple(pw_weight.shape) == (channels, channels)
        and pw_scale_u8.dtype == torch.uint8 and pw_scale_u8.is_contiguous()
        and tuple(pw_scale_u8.shape) == (channels, channels // 32)
        and pw_bias.dtype == torch.bfloat16 and pw_bias.is_contiguous() and tuple(pw_bias.shape) == (channels,)
        and batch * -(-height // th) <= _GRID_LIMIT
        and _depthwise_sm90_available()
    )


@ops.depthwise5x5_relu_pointwise_mxfp8.register(
    "cuda", device=_HOPPER, requires=[Feature.NVCC, Feature.MMA_SYNC, Feature.FP8_E4M3],
    priority=1, when=_dwpw_mxfp8_sm90_eligible,
)
def _dwpw_mxfp8_impl(
    value, dw_weight, dw_bias, pw_weight, pw_scale_swizzled, pw_scale_u8, pw_bias
) -> Tensor:
    return _dwpw_mxfp8(value, dw_weight, dw_bias, pw_weight, pw_scale_u8, pw_bias)
