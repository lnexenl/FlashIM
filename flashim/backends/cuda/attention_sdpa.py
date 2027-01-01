"""Hopper ``sm_90a`` WGMMA SDPA kernel (``csrc/sdpa_sm90.cu``).

Non-causal, mask-free scaled dot-product attention for ``head_dim == 64`` in BF16 and FP16, compiled with
``-gencode=arch=compute_90a,code=sm_90a`` for Hopper ``wgmma`` instructions. Registered with
``requires=[Feature.WGMMA, Feature.NVCC]``.

Measured on NVIDIA H800 (``sm_90a``, 132 SMs, interleaved best-of-2 vs cuDNN SDPA):
- Non-multiple-of-128 KV lengths and short sequences (``sk >= 256`` and ``sk % 128 != 0 or sk <= 1024``) beat
  cuDNN SDPA by 1.03x-1.18x: ``[1,16,2505,64]`` 1.18x (0.074 vs 0.087 ms), ``[1,16,5377,64]`` 1.10x (0.303 vs
  0.335 ms), ``[1,16,768,64]`` FP16 1.05x, ``[1,12,768,64]`` FP16 1.06x, ``[1,12,5000,64]`` 1.04x,
  ``[2,12,2500,64]`` 1.04x.
- Large exact-multiple-of-128 lengths (e.g. ``sk == 4096``, where cuDNN hits 451 TFLOPS) are left to cuDNN via
  the ``when`` predicate.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import logging
import math
import os
import platform
import shutil
import subprocess
from pathlib import Path

import torch
from torch import Tensor

from flashim import ops
from flashim.backends.cuda import _cache_dir
from flashim.backends.cuda._flags import FLAGS as _FLAGS
from flashim.ops._registry import DeviceSpec
from flashim.platforms import Feature
from flashim.platforms.nvidia import nvcc_path

logger = logging.getLogger(__name__)
_SOURCE = Path(__file__).parent / "csrc" / "sdpa_sm90.cu"
_DTYPES = {torch.bfloat16: 0, torch.float16: 1}


@functools.cache
def _library() -> ctypes.CDLL | None:
    """JIT-compile (or load from cache) ``csrc/sdpa_sm90.cu`` with ``-gencode=arch=compute_90a,code=sm_90a``."""
    nvcc = shutil.which("nvcc") or nvcc_path()
    if nvcc is None:
        logger.warning("nvcc not found: CUDA C++ kernel 'sdpa_sm90' unavailable, using the fallback")
        return None
    arch = "sm_90a"
    key = hashlib.sha256(_SOURCE.read_bytes() + f"{arch}{nvcc}{_FLAGS}{platform.machine()}".encode()).hexdigest()[:16]
    library_path = _cache_dir() / f"sdpa_sm90-{arch}-{key}.so"
    if not library_path.is_file():
        library_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = library_path.with_suffix(f".{os.getpid()}.tmp")
        result = subprocess.run(
            [nvcc, *_FLAGS, "-gencode=arch=compute_90a,code=sm_90a", "-o", str(temporary), str(_SOURCE)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            logger.warning("building CUDA kernel 'sdpa_sm90' failed, using the fallback:\n%s", result.stderr[-2000:])
            return None
        temporary.replace(library_path)
    lib = ctypes.CDLL(str(library_path))
    lib.launch_sdpa_sm90_hd64.argtypes = (
        [ctypes.c_void_p] * 4
        + [ctypes.c_int] * 6
        + [ctypes.c_float]
        + [ctypes.c_longlong] * 12
        + [ctypes.c_void_p]
    )
    lib.launch_sdpa_sm90_hd64.restype = ctypes.c_int
    return lib


@torch.compiler.assume_constant_result
def _available() -> bool:
    return _library() is not None


@torch.library.custom_op("flashim::sdpa_sm90_cuda", mutates_args=())
def sdpa_sm90(q: Tensor, k: Tensor, v: Tensor, scale: float | None = None) -> Tensor:
    """Non-causal SDPA ``[B, H, Sq, 64]`` x ``[B, H, Sk, 64]`` (BF16/FP16) on Hopper ``sm_90a``."""
    if q.data_ptr() % 16:
        q = q.contiguous()
    if k.data_ptr() % 16:
        k = k.contiguous()
    if v.data_ptr() % 16:
        v = v.contiguous()
    batch, heads, sq, head_dim = q.shape
    sk = k.shape[2]
    out = torch.empty((batch, heads, sq, head_dim), device=q.device, dtype=q.dtype)
    eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    variant = int(os.environ.get("FLASHIM_SDPA_SM90_VARIANT", "-1"))
    code = _library().launch_sdpa_sm90_hd64(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        out.data_ptr(),
        _DTYPES[q.dtype],
        variant,
        batch,
        heads,
        sq,
        sk,
        eff_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    if code != 0:
        raise RuntimeError(f"sdpa_sm90 launch failed (code {code}) for Q={tuple(q.shape)} K={tuple(k.shape)}")
    return out


@sdpa_sm90.register_fake
def _(q: Tensor, k: Tensor, v: Tensor, scale: float | None = None) -> Tensor:
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


def _eligible(q: Tensor, k: Tensor, v: Tensor) -> bool:
    if (
        torch.is_grad_enabled()
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.dtype not in _DTYPES
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or q.shape[3] != 64
        or k.shape[3] != 64
        or v.shape[3] != 64
        or q.shape[:2] != k.shape[:2]
        or q.shape[:2] != v.shape[:2]
        or k.shape[2] != v.shape[2]
        or q.shape[0] <= 0
        or q.shape[1] <= 0
        or q.shape[2] <= 0
        or k.shape[2] <= 0
    ):
        return False
    # Dispatch only on shapes where sm_90a WGMMA beats cuDNN SDPA on H800:
    # non-multiple-of-128 KV lengths (5377, 2505, 5000, 2500, 3202, 2402, 736) or short sequences (<= 1024, e.g. 768).
    sk = k.shape[2]
    if sk < 256 or (sk > 1024 and sk % 128 == 0):
        return False
    # 16-byte aligned strides along B, H, S (8 elements for BF16/FP16) and contiguous D.
    if q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1:
        return False
    if any(s % 8 != 0 for s in (*q.stride()[:3], *k.stride()[:3], *v.stride()[:3])):
        return False
    return _available()


@ops.sdpa.register(
    "cuda_sm90",
    device=DeviceSpec("cuda", min_capability=(9, 0), max_capability=(9, 0)),
    requires=[Feature.WGMMA, Feature.NVCC],
    priority=1,
    when=_eligible,
)
def _sdpa_sm90_impl(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    return sdpa_sm90(q, k, v)
