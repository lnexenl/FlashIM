"""Fused CUDA C++ ``ops.simple_nms`` / ``ops.simple_nms_detect`` (``csrc/simple_nms.cu``): exact bit-identical
two-round fast NMS in shared memory using separable 1D max/OR (1 launch for ``radius=2``, 2 launches for ``radius=4``),
replacing 16 full-res DRAM passes (5x ``F.max_pool2d`` + masks) across SuperPoint, ALIKE, and ALIKED. The last launch
also applies the border / threshold and compacts the packed hit indices, so no scan over the map is needed."""

from __future__ import annotations

import ctypes

import torch
from torch import Tensor

from flashim import ops
from flashim.backends.cuda import load
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature

_ARGTYPES = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]


def _library() -> ctypes.CDLL | None:
    library = load("simple_nms")
    if library is not None and not getattr(library, "_flashim_ready", False):
        library.launch_simple_nms.argtypes = _ARGTYPES
        library.launch_simple_nms.restype = ctypes.c_int
        library._flashim_ready = True
    return library


@torch.compiler.assume_constant_result
def _available() -> bool:
    return _library() is not None


def _launch_simple_nms(
    scores: Tensor, radius: int, threshold: float = 0.0, border: int = 0, detect: bool = False
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    sc = scores.contiguous()
    if sc.ndim == 3:
        b, h, w = sc.shape
    else:
        b, _, h, w = sc.shape
    out = torch.empty_like(sc)
    scratch = torch.empty((b, h, w), device=sc.device, dtype=torch.uint8) if radius == 4 else out
    idx = torch.empty((b, h * w), device=sc.device, dtype=torch.int32) if detect else None
    counts = torch.zeros((b,), device=sc.device, dtype=torch.int32) if detect else None
    code = _library().launch_simple_nms(
        sc.data_ptr(), scratch.data_ptr(), out.data_ptr(),
        None if idx is None else idx.data_ptr(), None if counts is None else counts.data_ptr(),
        b, h, w, radius, threshold, border,
        torch.cuda.current_stream(sc.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"simple_nms launch failed (code {code}) for {tuple(sc.shape)} r={radius}")
    return out, idx, counts


@torch.library.custom_op("flashim::simple_nms_cuda", mutates_args=())
def _simple_nms_cuda(scores: Tensor, radius: int) -> Tensor:
    return _launch_simple_nms(scores, radius)[0]


@_simple_nms_cuda.register_fake
def _(scores: Tensor, radius: int) -> Tensor:
    return torch.empty_like(scores)


@torch.library.custom_op("flashim::simple_nms_detect_cuda", mutates_args=())
def _simple_nms_detect_cuda(scores: Tensor, radius: int, threshold: float, border: int) -> tuple[Tensor, Tensor, Tensor]:
    out, idx, counts = _launch_simple_nms(scores, radius, threshold, border, True)
    return out, idx, counts


@_simple_nms_detect_cuda.register_fake
def _(scores: Tensor, radius: int, threshold: float, border: int) -> tuple[Tensor, Tensor, Tensor]:
    b, h, w = scores.shape[0], scores.shape[-2], scores.shape[-1]
    return (
        torch.empty_like(scores),
        torch.empty((b, h * w), dtype=torch.int32, device=scores.device),
        torch.empty((b,), dtype=torch.int32, device=scores.device),
    )


def _eligible(scores: Tensor, radius: int) -> bool:
    return (
        scores.is_cuda and scores.dtype == torch.float32
        and radius in (2, 4)
        and (scores.ndim == 3 or (scores.ndim == 4 and scores.shape[1] == 1))
        and scores.shape[-2] > 0 and scores.shape[-1] > 0
        and _available()
    )


@ops.simple_nms.register(
    "cuda", device=DeviceSpec("cuda"), requires=[Feature.NVCC], priority=1, when=_eligible
)
def _simple_nms_impl(scores: Tensor, radius: int) -> Tensor:
    return _simple_nms_cuda(scores, radius)


def _detect_eligible(scores: Tensor, radius: int, threshold: float, border: int = 0) -> bool:
    return _eligible(scores, radius) and border >= 0


@ops.simple_nms_detect.register(
    "cuda", device=DeviceSpec("cuda"), requires=[Feature.NVCC], priority=1, when=_detect_eligible
)
def _simple_nms_detect_impl(scores: Tensor, radius: int, threshold: float, border: int = 0) -> tuple:
    return _simple_nms_detect_cuda(scores, radius, threshold, border)
