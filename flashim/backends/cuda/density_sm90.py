"""CUDA C++ D=4 register-specialized split-N Gaussian KDE (``csrc/kde_density.cu``).

Uses ``float4`` coalesced loads, shared-memory point tiling, QPT=2 register blocking, and a norm-expanded
4-FMA inner loop to saturate SFU ``exp2f`` throughput across all SMs.

Measured on sm_90 (NVIDIA H800, RoMa/UFM/Tiny-RoMa/RoMaV2 ``[20000, 4]`` FP32, vs Triton):
- 0.281 -> 0.178 ms (1.58x, max_err <= 2e-3 in FP16)
"""

from __future__ import annotations

import ctypes
import math

import torch
from torch import Tensor

from flashim import ops
from flashim.backends.cuda import load
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature

_MIN_N = 4096


def _library() -> ctypes.CDLL | None:
    library = load("kde_density")
    if library is not None and not getattr(library, "_flashim_ready", False):
        library.launch_kde_d4.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
        )
        library.launch_kde_d4.restype = ctypes.c_int
        library._flashim_ready = True
    return library


@torch.compiler.assume_constant_result
def _available() -> bool:
    return _library() is not None


@torch.library.custom_op("flashim::kde_density_d4_cuda", mutates_args=())
def _kde_density_d4_cuda(x: Tensor, std: float) -> Tensor:
    batched = x.ndim == 3
    b, n = (x.shape[0], x.shape[1]) if batched else (1, x.shape[0])
    x_c = x.float().contiguous()
    out = torch.empty((b, n) if batched else (n,), device=x.device, dtype=torch.float16)
    qpt = 2
    split_n = min(32, max(1, n // 512))
    partials = (
        torch.empty((b, split_n, n), device=x.device, dtype=torch.float32)
        if split_n > 1
        else torch.empty(0, device=x.device, dtype=torch.float32)
    )
    neg_scale_log2 = -1.0 / (2.0 * std * std) * math.log2(math.e)
    lib = _library()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    code = lib.launch_kde_d4(
        x_c.data_ptr(), partials.data_ptr(), out.data_ptr(), b, n, split_n, qpt, neg_scale_log2, stream
    )
    if code != 0:
        raise RuntimeError(f"launch_kde_d4 failed (CUDA error {code})")
    return out


@_kde_density_d4_cuda.register_fake
def _(x: Tensor, std: float) -> Tensor:
    del std
    shape = (x.shape[0], x.shape[1]) if x.ndim == 3 else (x.shape[0],)
    return x.new_empty(shape, dtype=torch.float16)


def _eligible(x: Tensor, std: float = 0.1) -> bool:
    del std
    if x.ndim == 2:
        n, d = x.shape
        return d == 4 and n >= _MIN_N and _available()
    if x.ndim == 3:
        b, n, d = x.shape
        return b > 0 and d == 4 and n >= _MIN_N and _available()
    return False


@ops.kde_density.register(
    "cuda", device=DeviceSpec("cuda", min_capability=(8, 0)), requires=[Feature.NVCC], priority=1, when=_eligible
)
def _kde_density_d4_cuda_impl(x: Tensor, std: float = 0.1) -> Tensor:
    return _kde_density_d4_cuda(x, std)
