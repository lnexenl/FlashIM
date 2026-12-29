"""Low-overhead CUDA C++ MXFP8 -> BF16 dequantization helpers for Hopper (``csrc/conv_sm90.cu``)."""

from __future__ import annotations

import ctypes

import torch
from torch import Tensor

from flashim.backends.cuda import load

_FN_W = None
_FN_X = None
_INIT_DONE = False


def _init() -> None:
    global _FN_W, _FN_X, _INIT_DONE
    _INIT_DONE = True
    library = load("conv_sm90")
    if library is None:
        return
    fn_w = library.launch_dequant_w_mxfp8_bf16
    fn_w.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn_w.restype = ctypes.c_int
    fn_x = library.launch_dequant_x_mxfp8_bf16
    fn_x.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_longlong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn_x.restype = ctypes.c_int
    _FN_W, _FN_X = fn_w, fn_x


def dequant_w_mxfp8_bf16(
    weight: Tensor,
    weight_exponent: Tensor,
    channel_exponent: Tensor,
    out: Tensor,
    taps: int,
    cin_blocks: int,
    cin_pad_blocks: int,
) -> bool:
    """Dequantize MXFP8 weight into BF16 ``out`` via a ~2 us ctypes CUDA launch; returns False if unavailable."""
    if not _INIT_DONE:
        _init()
    if _FN_W is None:
        return False
    code = _FN_W(
        weight.data_ptr(),
        weight_exponent.data_ptr(),
        channel_exponent.data_ptr(),
        out.data_ptr(),
        weight.shape[0],
        taps,
        cin_blocks,
        cin_pad_blocks,
        torch.cuda.current_stream(weight.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"launch_dequant_w_mxfp8_bf16 failed (code {code})")
    return True


def dequant_x_mxfp8_bf16(x: Tensor, out: Tensor, pixels: int, cin: int, cin_pad: int) -> bool:
    """Cast E4M3 activation into BF16 ``out`` (with optional zero-pad) via ctypes CUDA launch."""
    if not _INIT_DONE:
        _init()
    if _FN_X is None:
        return False
    code = _FN_X(
        x.data_ptr(),
        out.data_ptr(),
        pixels,
        cin,
        cin_pad,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"launch_dequant_x_mxfp8_bf16 failed (code {code})")
    return True
