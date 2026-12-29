"""CUDA C++ vectorized float4 two-pass dual-softmax mutual matching (``csrc/dual_softmax_sm90.cu``).

Reads ``sim [L, S]`` twice in 256-column bands with 2x ``float4`` loads per lane (keeping band partials within
H800's 50 MB L2 cache), log2-space branch-predicted single-``exp2f`` online LSE updates, and fused bias +
mutual-match extraction.

Measured on sm_90 (NVIDIA H800, vs Triton):
- (29600, 28800) eLoFTR/LoFTR: 3.925 -> 2.801 ms (1.40x)
- (16800, 16500) LoFTR:        1.306 -> 1.010 ms (1.29x)
- (8192, 8192):                0.529 -> 0.308 ms (1.72x)
"""

from __future__ import annotations

import ctypes

import torch
from torch import Tensor

from flashim import ops
from flashim.backends.cuda import load
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature

_BLOCK_N = 256
_MIN_ELEMENTS = 1 << 22  # 4M elements (>= 2048x2048); smaller L2-resident matrices stay on Triton


def _library() -> ctypes.CDLL | None:
    library = load("dual_softmax_sm90")
    if library is not None and not getattr(library, "_flashim_ready", False):
        library.launch_dual_softmax_mutual.argtypes = (
            [ctypes.c_void_p] * 13 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        library.launch_dual_softmax_mutual.restype = ctypes.c_int
        library._flashim_ready = True
    return library


@torch.compiler.assume_constant_result
def _available() -> bool:
    return _library() is not None


@torch.library.custom_op("flashim::dual_softmax_mutual_cuda", mutates_args=())
def _dual_softmax_mutual_cuda(
    sim: Tensor, row_bias: Tensor | None, col_bias: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    rows, cols = sim.shape
    device = sim.device
    bands = (cols + _BLOCK_N - 1) // _BLOCK_N
    split_m = min(64, max(1, (rows + 255) // 256))

    rb = None if row_bias is None else row_bias.float().contiguous()
    cb = None if col_bias is None else col_bias.float().contiguous()

    row_term = torch.empty(rows, device=device, dtype=torch.float32)
    col_term = torch.empty(cols, device=device, dtype=torch.float32)
    col_buf_a = (
        torch.empty((split_m, cols), device=device, dtype=torch.float32)
        if split_m > 1
        else torch.empty(0, device=device, dtype=torch.float32)
    )
    col_buf_b = (
        torch.empty((split_m, cols), device=device, dtype=torch.float32)
        if split_m > 1
        else torch.empty(0, device=device, dtype=torch.float32)
    )
    row_buf_a = torch.empty((bands, rows), device=device, dtype=torch.float32)
    row_buf_b = torch.empty((bands, rows), device=device, dtype=torch.float32)
    best_row = torch.empty(cols, device=device, dtype=torch.int32)
    log_conf = torch.empty(rows, device=device, dtype=torch.float32)
    index_out = torch.empty(rows, device=device, dtype=torch.int64)
    mutual_out = torch.empty(rows, device=device, dtype=torch.bool)

    lib = _library()
    stream = torch.cuda.current_stream(device).cuda_stream
    code = lib.launch_dual_softmax_mutual(
        sim.data_ptr(),
        0 if rb is None else rb.data_ptr(),
        0 if cb is None else cb.data_ptr(),
        row_term.data_ptr(),
        col_term.data_ptr(),
        col_buf_a.data_ptr(),
        col_buf_b.data_ptr(),
        row_buf_a.data_ptr(),
        row_buf_b.data_ptr(),
        best_row.data_ptr(),
        log_conf.data_ptr(),
        index_out.data_ptr(),
        mutual_out.data_ptr(),
        rows,
        cols,
        split_m,
        stream,
    )
    if code != 0:
        raise RuntimeError(f"launch_dual_softmax_mutual failed (CUDA error {code})")
    return log_conf, index_out, mutual_out


@_dual_softmax_mutual_cuda.register_fake
def _(
    sim: Tensor, row_bias: Tensor | None, col_bias: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    rows = sim.shape[0]
    return (
        sim.new_empty((rows,), dtype=torch.float32),
        sim.new_empty((rows,), dtype=torch.int64),
        sim.new_empty((rows,), dtype=torch.bool),
    )


def _eligible(sim: Tensor, row_bias: Tensor | None = None, col_bias: Tensor | None = None) -> bool:
    del row_bias, col_bias
    return (
        sim.ndim == 2
        and sim.dtype == torch.float32
        and sim.is_contiguous()
        and sim.numel() >= _MIN_ELEMENTS
        and sim.shape[0] < 2**31
        and sim.shape[1] < 2**31
        and _available()
    )


@ops.dual_softmax_mutual.register(
    "cuda", device=DeviceSpec("cuda", min_capability=(9, 0)), requires=[Feature.NVCC], priority=1, when=_eligible
)
def _dual_softmax_mutual_cuda_impl(
    sim: Tensor, row_bias: Tensor | None = None, col_bias: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    return _dual_softmax_mutual_cuda(sim, row_bias, col_bias)
