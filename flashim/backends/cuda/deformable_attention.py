"""Hand-tuned CUDA C++ multi-scale deformable attention (``csrc/deformable_attention.cu``).

Tuned on H800 (sm_90): 4 lanes/query ``uint4`` BF16 (measured 1.61-1.64x over Triton on real RDD/TraqPoint
shapes vs 1.10x for 8-lane ``uint2`` and 0.59x for 16/32-lane), compile-time ``(L, P)`` specialization for
RDD ``(5, 8)`` and TraqPoint ``(4, 8)`` (0 B stack frame, 0 spills, 63-64 regs), register-resident FP32 softmax
via warp shuffles, branchless inline PTX predicated ``ld.global.nc.v4.u32`` with ``fl == 0`` skip, and exact
INT32 bit-shift BF16->FP32 unpack (~10% faster than ``__bfloat1622float2`` PRMT on sm_90).
"""

from __future__ import annotations

import ctypes

import torch
from torch import Tensor

from flashim import ops
from flashim.backends.cuda import load
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature

_DTYPE_CODE = {torch.float32: 0, torch.bfloat16: 1}
_MAX_LEVELS = 8
_MAX_K = 64


def _library() -> ctypes.CDLL | None:
    library = load("deformable_attention")
    if library is not None and not getattr(library, "_flashim_ready", False):
        library.launch_deformable_attention.argtypes = (
            [ctypes.c_void_p] * 5  # value, offsets, weights, reference, out
            + [ctypes.POINTER(ctypes.c_int)]  # shapes_hw
            + [ctypes.c_int] * 17  # N, tokens, queries, M, L, P, D, strides(6), dtypes(3), softmax
            + [ctypes.c_void_p]  # stream
        )
        library.launch_deformable_attention.restype = ctypes.c_int
        library._flashim_ready = True
    return library


@torch.compiler.assume_constant_result
def _available() -> bool:
    return _library() is not None


def _last_index(tensor: Tensor) -> int:
    total = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        if size == 0:
            return 0
        total += (size - 1) * stride
    return total


def _eligible(
    value: Tensor,
    offsets: Tensor,
    weights: Tensor,
    reference: Tensor,
    spatial_shapes: tuple[tuple[int, int], ...],
    softmax: bool = False,
) -> bool:
    if torch.is_grad_enabled() and any(t.requires_grad for t in (value, offsets, weights, reference)):
        return False
    if not (value.is_cuda and offsets.is_cuda and weights.is_cuda and reference.is_cuda):
        return False
    if value.ndim != 4 or offsets.ndim != 6 or weights.ndim != 5 or reference.ndim != 3:
        return False
    val_code = _DTYPE_CODE.get(value.dtype)
    off_code = _DTYPE_CODE.get(offsets.dtype)
    wt_code = _DTYPE_CODE.get(weights.dtype)
    if val_code is None or off_code is None or wt_code is None:
        return False
    # Supported dtype triples: (bf16, bf16, bf16), (bf16, bf16, fp32), (bf16, fp32, fp32), (fp32, fp32, fp32)
    if val_code == 1 and (off_code == 0 and wt_code == 1):
        return False
    if val_code == 0 and (off_code != 0 or wt_code != 0 or value.shape[-1] != 32):
        return False
    d = value.shape[-1]
    if val_code == 1 and d not in (16, 32, 64, 128):
        return False
    levels, points = offsets.shape[3], offsets.shape[4]
    if levels == 0 or levels > _MAX_LEVELS or levels * points > _MAX_K or levels != len(spatial_shapes):
        return False
    if value.shape[1] != sum(h * w for h, w in spatial_shapes):
        return False
    if _last_index(value) >= 2**31 or _last_index(offsets) >= 2**31 or _last_index(weights) >= 2**31:
        return False
    if _last_index(reference) >= 2**31:
        return False
    if not (offsets[0, 0].is_contiguous() and weights[0, 0].is_contiguous()):
        return False
    return _available()


@torch.library.custom_op("flashim::deformable_attention_cuda", mutates_args=())
def _deformable_attention_cuda(
    value: Tensor,
    offsets: Tensor,
    weights: Tensor,
    reference: Tensor,
    shapes: list[int],
    softmax: bool,
) -> Tensor:
    n, tokens, m, d = value.shape
    queries, levels, points = offsets.shape[1], offsets.shape[3], offsets.shape[4]
    value_c = value.contiguous()
    off_align = 4 if offsets.dtype == torch.bfloat16 else 8
    if offsets.data_ptr() % off_align != 0 or offsets.stride(0) % 2 != 0 or offsets.stride(1) % 2 != 0:
        offsets = offsets.contiguous()
    ref_c = reference.float()
    if ref_c.stride(-1) != 1 or ref_c.data_ptr() % 8 != 0 or ref_c.stride(0) % 2 != 0 or ref_c.stride(1) % 2 != 0:
        ref_c = ref_c.contiguous()
    out = torch.empty((n, queries, m * d), device=value_c.device, dtype=value_c.dtype)
    if n == 0 or queries == 0 or m == 0:
        return out
    shapes_arr = (ctypes.c_int * len(shapes))(*shapes)
    code = _library().launch_deformable_attention(
        value_c.data_ptr(),
        offsets.data_ptr(),
        weights.data_ptr(),
        ref_c.data_ptr(),
        out.data_ptr(),
        shapes_arr,
        n,
        tokens,
        queries,
        m,
        levels,
        points,
        d,
        offsets.stride(0),
        offsets.stride(1),
        weights.stride(0),
        weights.stride(1),
        ref_c.stride(0),
        ref_c.stride(1),
        _DTYPE_CODE[value_c.dtype],
        _DTYPE_CODE[offsets.dtype],
        _DTYPE_CODE[weights.dtype],
        int(softmax),
        torch.cuda.current_stream(value_c.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(
            f"deformable_attention CUDA launch failed (error {code}) for value={tuple(value_c.shape)} "
            f"offsets={tuple(offsets.shape)} softmax={softmax}"
        )
    return out


@_deformable_attention_cuda.register_fake
def _(value: Tensor, offsets: Tensor, weights: Tensor, reference: Tensor, shapes: list[int], softmax: bool) -> Tensor:
    return value.new_empty(value.shape[0], offsets.shape[1], value.shape[2] * value.shape[3])


@ops.deformable_attention.register(
    "cuda", device=DeviceSpec("cuda"), requires=[Feature.NVCC], priority=1, when=_eligible
)
def _deformable_attention_cuda_impl(
    value: Tensor,
    offsets: Tensor,
    weights: Tensor,
    reference: Tensor,
    spatial_shapes: tuple[tuple[int, int], ...],
    softmax: bool = False,
) -> Tensor:
    flat = [size for shape in spatial_shapes for size in shape]
    return _deformable_attention_cuda(value, offsets, weights, reference, flat, softmax)
