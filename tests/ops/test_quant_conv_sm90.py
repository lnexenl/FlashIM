"""Hopper (sm_90) quantized conv2d tests: ``int8_conv2d``, ``int8_conv2d_maxpool``, and ``mxfp8_conv2d``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flashim import ops
from flashim.platforms import Feature, platform_for

DEV = torch.device("cuda")

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available() or Feature.WGMMA not in platform_for(DEV).features,
        reason="requires Hopper (sm_90 / Feature.WGMMA)",
    ),
]


@pytest.mark.parametrize(
    "b,h,w,cin,cout,kh,kw,sh,sw,ph,pw,dh,dw",
    [
        (1, 17, 19, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1),
        (2, 15, 23, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1),
        (1, 192, 192, 196, 196, 3, 3, 1, 1, 1, 1, 1, 1),  # unaligned Cin=196 with rows >= 32768 -> padded to 256
        (1, 21, 27, 224, 224, 3, 3, 1, 1, 1, 1, 1, 1),
        (1, 13, 17, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1),
        (1, 11, 15, 512, 512, 3, 3, 1, 1, 1, 1, 1, 1),
        (1, 25, 33, 128, 196, 3, 3, 2, 2, 1, 1, 1, 1),  # stride 2, non-pow2 Cout
        (2, 19, 21, 64, 128, 1, 1, 1, 1, 0, 0, 1, 1),  # 1x1 fast path
        (1, 17, 19, 96, 64, 5, 5, 1, 1, 2, 2, 1, 1),  # 5x5
        (1, 19, 23, 8, 16, 7, 7, 2, 2, 3, 3, 1, 1),  # Cin < 32, 7x7 stride 2
        (1, 17, 19, 32, 32, 3, 3, 1, 1, 2, 2, 2, 2),  # dilation 2
    ],
)
@pytest.mark.parametrize("has_bias", [True, False])
def test_int8_conv2d_sm90(b, h, w, cin, cout, kh, kw, sh, sw, ph, pw, dh, dw, has_bias):
    """Bit-identical to the reference and the generic Triton impl across all real & ragged shapes."""
    torch.manual_seed(0)
    x = torch.randint(-127, 127, (b, h, w, cin), dtype=torch.int8, device=DEV)
    weight = torch.randint(-127, 127, (cout, kh * kw * cin), dtype=torch.int8, device=DEV)
    a_scale = torch.tensor(0.017, device=DEV)
    w_scale = torch.rand(cout, device=DEV) * 0.01 + 0.001
    bias = torch.randn(cout, device=DEV, dtype=torch.bfloat16) if has_bias else None
    args = (x, weight, a_scale, w_scale, bias, kh, kw, sh, sw, ph, pw, dh, dw)

    assert ops.int8_conv2d.explain(*args)["triton_sm90"] == "selected"
    fast = ops.int8_conv2d.get("triton_sm90")(*args)
    ref = ops.int8_conv2d.get("reference")(*args)
    assert fast.shape == ref.shape and fast.dtype == torch.bfloat16
    assert torch.equal(fast, ref)

    # ReLU + chained output quantization
    out_scale = torch.tensor(0.05, device=DEV)
    chained = ops.int8_conv2d.get("triton_sm90")(*args, relu=True, out_scale=out_scale)
    expected_q = ops.quantize_int8.get("triton")(F.relu(fast), out_scale).values
    assert chained.dtype == torch.int8 and torch.equal(chained, expected_q)


def test_int8_conv2d_sm90_small_unaligned_cin_falls_back_to_triton():
    """Unaligned Cin>=64 with small output rows (e.g. XoFTR Cin=196) falls back to triton to avoid pad overhead."""
    x = torch.randint(-127, 127, (1, 118, 160, 196), dtype=torch.int8, device=DEV)
    weight = torch.randint(-127, 127, (196, 9 * 196), dtype=torch.int8, device=DEV)
    a_scale = torch.tensor(0.02, device=DEV)
    w_scale = torch.rand(196, device=DEV) * 0.01 + 1e-3
    bias = torch.randn(196, device=DEV, dtype=torch.bfloat16)
    explain = ops.int8_conv2d.explain(x, weight, a_scale, w_scale, bias, 3, 3, 1, 1, 1, 1, 1, 1)
    assert explain["triton"] == "selected"
    assert explain["triton_sm90"] != "selected"


def test_int8_conv2d_sm90_residual_and_maxpool():
    torch.manual_seed(1)
    x = torch.randint(-127, 127, (2, 18, 22, 128), dtype=torch.int8, device=DEV)
    weight = torch.randint(-127, 127, (128, 9 * 128), dtype=torch.int8, device=DEV)
    a_scale = torch.tensor(0.02, device=DEV)
    w_scale = torch.rand(128, device=DEV) * 0.01 + 0.001
    bias = torch.randn(128, device=DEV, dtype=torch.bfloat16)
    res = torch.randn(2, 128, 18, 22, device=DEV, dtype=torch.bfloat16).permute(0, 2, 3, 1)
    res_scale = torch.rand(128, device=DEV, dtype=torch.bfloat16)
    args = (x, weight, a_scale, w_scale, bias, 3, 3, 1, 1, 1, 1, 1, 1)

    fast_res = ops.int8_conv2d.get("triton_sm90")(*args, relu=True, residual=res, residual_scale=res_scale)
    tri_res = ops.int8_conv2d.get("triton")(*args, relu=True, residual=res, residual_scale=res_scale)
    assert torch.equal(fast_res, tri_res)

    out_scale = torch.tensor(0.08, device=DEV)
    assert ops.int8_conv2d_maxpool.explain(*args, relu=True, out_scale=out_scale)["triton_sm90"] == "selected"
    out_fast, pool_fast = ops.int8_conv2d_maxpool.get("triton_sm90")(*args, relu=True, out_scale=out_scale)
    out_tri, pool_tri = ops.int8_conv2d_maxpool.get("triton")(*args, relu=True, out_scale=out_scale)
    assert torch.equal(out_fast, out_tri) and torch.equal(pool_fast, pool_tri)


@pytest.mark.parametrize(
    "b,h,w,cin,cout,kh,kw,sh,sw,ph,pw,dh,dw",
    [
        (1, 17, 19, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1),
        (2, 15, 23, 128, 128, 3, 3, 1, 1, 1, 1, 1, 1),  # Strategy B (dequant X + W)
        (1, 21, 27, 224, 224, 3, 3, 1, 1, 1, 1, 1, 1),  # Strategy B with Cin 224 -> 256 pad
        (1, 21, 27, 224, 196, 3, 3, 1, 1, 1, 1, 1, 1),  # Strategy B, non-pow2 Cout
        (1, 13, 17, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1),
        (1, 11, 15, 512, 512, 3, 3, 1, 1, 1, 1, 1, 1),
        (1, 25, 33, 128, 196, 3, 3, 2, 2, 1, 1, 1, 1),  # Strategy A (stride 2)
        (2, 19, 21, 128, 128, 1, 1, 1, 1, 0, 0, 1, 1),  # Strategy A (1x1)
        (1, 17, 19, 96, 64, 5, 5, 1, 1, 2, 2, 1, 1),  # Strategy A (Cin < 128, 5x5)
        (1, 17, 19, 32, 32, 3, 3, 1, 1, 2, 2, 2, 2),  # Strategy A (Cin=32, dilation 2)
    ],
)
@pytest.mark.parametrize("has_bias", [True, False])
def test_mxfp8_conv2d_sm90(b, h, w, cin, cout, kh, kw, sh, sw, ph, pw, dh, dw, has_bias):
    """Exact BF16 dequant + BF16 wgmma vs exact FP64 ground truth and chaining."""
    torch.manual_seed(0)
    x = (torch.randn(b, h, w, cin, device=DEV) * 2).to(torch.float8_e4m3fn)
    cexp = torch.randint(-6, 3, (cin // 32,), dtype=torch.int8, device=DEV)
    cexp[0] = -127  # exercise zero-block sentinel
    weight = (torch.randn(cout, kh * kw * cin, device=DEV) * 2).to(torch.float8_e4m3fn)
    wexp = torch.randint(-9, -3, (cout, kh * kw * cin // 32), dtype=torch.int8, device=DEV)
    wexp[0, 0] = -127
    bias = torch.randn(cout, device=DEV, dtype=torch.bfloat16) if has_bias else None
    args = (x, cexp, weight, wexp, bias, kh, kw, sh, sw, ph, pw, dh, dw)

    is_sm90 = kh * kw >= 4 and cin >= 128
    expected_impl = "triton_sm90" if is_sm90 else "triton"
    assert ops.mxfp8_conv2d.explain(*args)[expected_impl] == "selected"
    fast = ops.mxfp8_conv2d(*args)

    # Exact FP64 mathematical reference of the quantized MXFP8 operands
    a_scale = torch.where(cexp == -127, 0.0, 2.0 ** cexp.double())
    w_scale = torch.where(wexp == -127, 0.0, 2.0 ** wexp.double())
    x_exact = (x.double().view(b, h, w, cin // 32, 32) * a_scale[None, None, None, :, None]).view(b, h, w, cin).permute(0, 3, 1, 2)
    w_exact = (weight.double().view(cout, kh * kw * cin // 32, 32) * w_scale[:, :, None]).view(cout, kh, kw, cin).permute(0, 3, 1, 2)
    exact = F.conv2d(x_exact, w_exact, None if bias is None else bias.double(), stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw)).permute(0, 2, 3, 1)
    exact_bf16 = exact.to(torch.bfloat16)

    assert fast.shape == exact_bf16.shape and fast.dtype == torch.bfloat16
    rel_err = ((fast.double() - exact).norm() / (exact.norm() + 1e-12)).item()
    mismatch = (fast != exact_bf16).float().mean().item()
    # triton_sm90 (BF16 wgmma) is ~80x tighter than triton (FP8 wgmma's 14-bit internal acc truncation)
    max_mismatch = 1e-2 if is_sm90 else 4e-2
    assert rel_err < 3e-3 and mismatch < max_mismatch, f"rel_err={rel_err:.2e}, mismatch={mismatch:.4%}"

    # ReLU + chained E4M3 output
    fused = ops.mxfp8_conv2d(*args, relu=True)
    assert torch.equal(fused, F.relu(fast))
    if cout % 32 == 0:
        out_exp = torch.randint(-6, 3, (cout // 32,), dtype=torch.int8, device=DEV)
        chained = ops.mxfp8_conv2d(*args, relu=True, out_exponent=out_exp)
        expected = ops.quantize_mxfp8.get("triton")(fused, out_exp).values
        assert chained.dtype == torch.float8_e4m3fn and torch.equal(chained.view(torch.uint8), expected.view(torch.uint8))


def test_mxfp8_conv2d_sm90_residual():
    torch.manual_seed(2)
    x = (torch.randn(1, 17, 19, 128, device=DEV) * 2).to(torch.float8_e4m3fn)
    cexp = torch.randint(-6, 3, (4,), dtype=torch.int8, device=DEV)
    weight = (torch.randn(128, 9 * 128, device=DEV) * 2).to(torch.float8_e4m3fn)
    wexp = torch.randint(-9, -3, (128, 9 * 4), dtype=torch.int8, device=DEV)
    bias = torch.randn(128, device=DEV, dtype=torch.bfloat16)
    res = torch.randn(1, 128, 17, 19, device=DEV, dtype=torch.bfloat16).permute(0, 2, 3, 1)
    res_scale = torch.rand(128, device=DEV, dtype=torch.bfloat16)
    args = (x, cexp, weight, wexp, bias, 3, 3, 1, 1, 1, 1, 1, 1)

    out = ops.mxfp8_conv2d.get("triton_sm90")(*args, relu=True, residual=res, residual_scale=res_scale)
    ref = ops.mxfp8_conv2d.get("triton")(*args, relu=True, residual=res, residual_scale=res_scale)
    assert ((out.float() - ref.float()).norm() / ref.float().norm()) < 5e-3
