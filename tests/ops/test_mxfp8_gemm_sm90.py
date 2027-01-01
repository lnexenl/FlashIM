"""Shape-sweep correctness and dispatch tests for Hopper (sm_90) MXFP8 GEMM kernels."""

from __future__ import annotations

import pytest
import torch

from flashim import ops
from flashim.platforms import Feature, platform_for
from flashim.quant.formats import mx
from flashim.quant.tensor import QuantizedWeight, quantize_static

pytestmark = pytest.mark.cuda
DEV = "cuda"

_needs_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or not platform_for(DEV).supports(Feature.WGMMA, Feature.TRITON, Feature.FP8_E4M3),
    reason="needs Hopper sm_90 (WGMMA + Triton + FP8_E4M3)",
)


@_needs_sm90
@pytest.mark.parametrize(
    "rows,k,n",
    [
        (1, 32, 128),
        (17, 96, 160),
        (77, 160, 128),
        (512, 256, 1024),
        (2505, 1024, 3072),
        (2505, 4096, 1024),
        (4096, 1024, 4096),
        (5377, 4096, 1024),
    ],
)
@pytest.mark.parametrize("has_bias", [False, True])
def test_mxfp8_linear_sm90_matches_reference(rows, k, n, has_bias):
    torch.manual_seed(0)
    x = torch.randn(rows, k, device=DEV) * 0.3
    if rows > 1:
        x[0, :32] = 0  # zero block (-127 exponent)
    w = QuantizedWeight.from_float(torch.randn(n, k, device=DEV) * 0.3)
    q = quantize_static(x, mx.calibrate_block32_exponent(x))
    bias = torch.randn(w.out_features, device=DEV, dtype=torch.bfloat16) if has_bias else None

    assert ops.mxfp8_linear.explain(q, bias, w)["triton_bf16_sm90"] == "selected"
    bound = ops.mxfp8_linear.bind(w)
    ops.reset_call_counts()
    fast = bound(q, bias)
    assert ops.call_counts()["mxfp8_linear"] == {"triton_bf16_sm90": 1}

    ref = ops.mxfp8_linear.get("reference")(q, bias, w)
    assert fast.shape == ref.shape and fast.dtype == torch.bfloat16
    rel = (fast.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert rel < 1e-3


@_needs_sm90
@pytest.mark.parametrize(
    "rows,k,n",
    [
        (1, 160, 32),
        (130, 192, 96),
        (4099, 512, 512),
        (8192, 576, 576),
        (4096, 1152, 1152),
    ],
)
@pytest.mark.parametrize("has_bias", [False, True])
def test_mxfp8_scaled_mm_sm90_matches_reference(rows, k, n, has_bias):
    torch.manual_seed(1)
    x = torch.randn(rows, k, device=DEV).relu() * torch.rand(rows, 1, device=DEV) * 4
    x[rows // 2, :32] = 0  # all-zero block (-127 exponent)
    a, a_exp = mx.quantize_dynamic_2d(x)
    w, w_exp = mx.quantize_dynamic_2d(torch.randn(n, k, device=DEV) * 0.2)
    a_s = mx.swizzle_scales(a_exp)
    w_s = mx.swizzle_scales(w_exp)
    bias = torch.randn(n, device=DEV, dtype=torch.bfloat16) if has_bias else None
    args = (a, w.t(), a_s, w_s, bias)

    assert ops.mxfp8_scaled_mm.explain(*args)["triton_bf16_sm90"] == "selected"
    ops.reset_call_counts()
    fast = ops.mxfp8_scaled_mm(*args)
    assert ops.call_counts()["mxfp8_scaled_mm"] == {"triton_bf16_sm90": 1}

    ref = ops.mxfp8_scaled_mm.get("reference")(*args)
    assert fast.shape == ref.shape == (rows, n) and fast.dtype == torch.bfloat16
    rel = (fast.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert rel < 1e-3
