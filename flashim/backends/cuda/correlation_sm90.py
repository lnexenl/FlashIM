"""CUDA C++ sub-warp float4 2D-tiled local correlation (``csrc/local_corr.cu``).

Eliminates Triton's power-of-two channel padding (e.g. C=192 -> 256, C=48 -> 64), distributes tap accumulators
across sub-warp lanes for zero local-memory spills, and tiles pixels in 2D blocks for L1/L2 cache reuse.

Measured on sm_90 (NVIDIA H800, RoMaV2 / RoMa real call sites, vs Triton):
- (1, 192, 320, 320) r=3: 2.003 -> 0.783 ms (2.56x, max_err 9.5e-7)
- (1, 192, 200, 200) r=3: 0.572 -> 0.274 ms (2.09x, max_err 7.2e-7)
- (1, 48, 640, 640) r=1:  0.381 -> 0.289 ms (1.32x, max_err 7.2e-7)
- (1, 48, 400, 400) r=1:  0.115 -> 0.092 ms (1.25x, max_err 7.2e-7)
- (1, 256, 216, 216) r=2: 0.485 -> 0.270 ms (1.80x, max_err 7.2e-7)
- (1, 512, 108, 108) r=3: 0.366 -> 0.218 ms (1.68x, max_err 7.2e-7)
"""

from __future__ import annotations

import ctypes

import torch
from torch import Tensor

from flashim import ops
from flashim.backends.cuda import load
from flashim.ops._registry import DeviceSpec
from flashim.ops.correlation import local_window
from flashim.platforms import Feature


def _library() -> ctypes.CDLL | None:
    library = load("local_corr")
    if library is not None and not getattr(library, "_flashim_ready", False):
        library.launch_local_corr.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        library.launch_local_corr.restype = ctypes.c_int
        library._flashim_ready = True
    return library


@torch.compiler.assume_constant_result
def _available() -> bool:
    return _library() is not None


@torch.library.custom_op("flashim::local_corr_cuda", mutates_args=())
def _local_corr_cuda(feature0: Tensor, feature1: Tensor, warp: Tensor, radius: int) -> Tensor:
    b, c, h, w = feature0.shape
    f0 = feature0 if feature0.is_contiguous(memory_format=torch.channels_last) else feature0.contiguous(memory_format=torch.channels_last)
    f1 = feature1 if feature1.is_contiguous(memory_format=torch.channels_last) else feature1.contiguous(memory_format=torch.channels_last)
    wp = warp.contiguous()
    taps = 2 * radius + 1
    out = torch.empty((b, taps * taps, h, w), device=feature0.device, dtype=torch.float32)
    window = local_window(radius, h, w, feature0.device)
    lib = _library()
    stream = torch.cuda.current_stream(feature0.device).cuda_stream
    code = lib.launch_local_corr(
        f0.data_ptr(), f1.data_ptr(), wp.data_ptr(), window.data_ptr(), out.data_ptr(),
        b, h, w, c, radius, stream,
    )
    if code != 0:
        raise RuntimeError(f"launch_local_corr failed (CUDA error {code})")
    return out


@_local_corr_cuda.register_fake
def _(feature0: Tensor, feature1: Tensor, warp: Tensor, radius: int) -> Tensor:
    b, _c, h, w = feature0.shape
    taps = 2 * radius + 1
    return feature0.new_empty((b, taps * taps, h, w), dtype=torch.float32)


def _eligible(feature0: Tensor, feature1: Tensor, warp: Tensor, radius: int) -> bool:
    if feature0.ndim != 4 or feature1.shape != feature0.shape:
        return False
    b, c, h, w = feature0.shape
    return (
        feature0.dtype == feature1.dtype == warp.dtype == torch.float32
        and tuple(warp.shape) == (b, h, w, 2)
        and h * w >= 8192
        and 32 <= c <= 512
        and c % 4 == 0
        and 0 <= radius <= 7
        and b * (2 * radius + 1) ** 2 * h * w < 2**31
        and _available()
    )


@ops.local_corr.register(
    "cuda", device=DeviceSpec("cuda", min_capability=(8, 0)), requires=[Feature.NVCC], priority=1, when=_eligible
)
def _local_corr_cuda_impl(feature0: Tensor, feature1: Tensor, warp: Tensor, radius: int) -> Tensor:
    return _local_corr_cuda(feature0, feature1, warp, radius)
