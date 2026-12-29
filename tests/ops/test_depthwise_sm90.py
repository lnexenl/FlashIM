"""Hopper (sm_90) CUDA C++ depthwise 5x5 kernels (``backends/cuda/csrc/depthwise_sm90.cu``):
``depthwise5x5_relu`` (BF16), ``depthwise5x5_relu_mxfp8`` (dynamic MXFP8 producer),
``depthwise5x5_relu_pointwise_mxfp8`` (fused E4M3 Two-Stage CTA for C in {128, 192}; C=512 uses composite),
and ``depthwise5x5_relu_pointwise_int8`` (fused INT8 Two-Stage CTA for C in {128, 192}).
"""

import pytest
import torch

from flashim import ops
from flashim.backends.cuda import conv as cuda_conv
from flashim.platforms import platform_for
from flashim.quant.formats import mx

pytestmark = pytest.mark.cuda
DEV = "cuda"


@pytest.fixture(autouse=True)
def _needs_sm90_nvcc():
    if platform_for(DEV).capability != (9, 0):
        pytest.skip("sm_90 kernels are registered for capability (9, 0) only")
    if not cuda_conv._depthwise_sm90_available():
        pytest.skip("nvcc unavailable")


def _dw_inputs(batch, channels, height, width, seed=0):
    torch.manual_seed(seed)
    x = (torch.randn(batch, channels, height, width, device=DEV) * 2).bfloat16().contiguous(
        memory_format=torch.channels_last
    )
    w = (torch.randn(25, channels, device=DEV) * 0.2).bfloat16().contiguous()
    b = torch.randn(channels, device=DEV) * 0.1
    return x, w, b


def _mxfp8_block_inputs(batch, channels, height, width, seed=0):
    x, dw, dwb = _dw_inputs(batch, channels, height, width, seed=seed)
    pw_f = torch.randn(channels, channels, device=DEV) * 0.1
    pw_q, pw_exp = mx.quantize_dynamic_2d(pw_f)
    pw_swiz = mx.swizzle_scales(pw_exp)
    pw_u8 = mx.exponent_to_e8m0(pw_exp).view(torch.uint8).contiguous()
    pwb = (torch.randn(channels, device=DEV) * 0.1).bfloat16().contiguous()
    return x, dw, dwb, pw_q, pw_swiz, pw_u8, pwb


def _int8_block_inputs(batch, channels, height, width, seed=0):
    x, dw, dwb = _dw_inputs(batch, channels, height, width, seed=seed)
    pw = torch.randint(-40, 40, (channels, channels), device=DEV, dtype=torch.int8)
    wsc = torch.rand(channels, device=DEV) * 0.01 + 1e-3
    pwb = (torch.randn(channels, device=DEV) * 0.1).bfloat16().contiguous()
    sc = torch.tensor(0.03, device=DEV)
    return x, dw, dwb, pw, wsc, pwb, sc


@pytest.mark.parametrize(
    "shape",
    [
        (2, 192, 432, 432),
        (2, 576, 216, 216),
        (2, 1152, 108, 108),
        (2, 1408, 54, 54),
        (2, 512, 64, 64),
        (1, 128, 37, 53),
        (1, 64, 1, 1),
        (3, 256, 17, 147),
    ],
)
def test_depthwise5x5_relu_bf16_sm90_bit_identical(shape):
    x, w, b = _dw_inputs(*shape)
    assert ops.depthwise5x5_relu.explain(x, w, b)["cuda"] == "selected"
    got = ops.depthwise5x5_relu(x, w, b)
    tri = ops.depthwise5x5_relu.get("triton")(x, w, b)
    assert torch.equal(got, tri)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 128, 640, 640),
        (2, 512, 320, 320),
        (2, 192, 432, 432),
        (2, 576, 216, 216),
        (2, 1152, 108, 108),
        (1, 128, 37, 53),
        (1, 64, 1, 1),
        (3, 256, 17, 147),
    ],
)
def test_depthwise5x5_relu_mxfp8_sm90(shape):
    x, w, b = _dw_inputs(*shape)
    assert ops.depthwise5x5_relu_mxfp8.explain(x, w, b)["cuda"] == "selected"
    q_got, s_got = ops.depthwise5x5_relu_mxfp8(x, w, b)
    q_tri, s_tri = ops.depthwise5x5_relu_mxfp8.get("triton")(x, w, b)
    assert q_got.shape == q_tri.shape and q_got.dtype == torch.float8_e4m3fn
    assert s_got.shape == s_tri.shape and s_got.dtype == torch.float8_e8m0fnu
    # Exact integer exponent ((u + 0x1FFFFF) >> 23) - 8 vs log2f(__fdividef(amax, 448)): < 1e-4 boundary ties.
    assert (q_got.view(torch.uint8) != q_tri.view(torch.uint8)).float().mean() < 1e-4
    assert (s_got.view(torch.uint8) != s_tri.view(torch.uint8)).float().mean() < 1e-4


@pytest.mark.parametrize(
    "shape",
    [
        (2, 128, 400, 400),
        (2, 192, 216, 216),
        (1, 128, 37, 53),
        (1, 192, 33, 19),
        (1, 128, 1, 1),
    ],
)
def test_depthwise5x5_relu_pointwise_mxfp8_sm90(shape):
    args = _mxfp8_block_inputs(*shape)
    assert ops.depthwise5x5_relu_pointwise_mxfp8.explain(*args)["cuda"] == "selected"
    got = ops.depthwise5x5_relu_pointwise_mxfp8(*args)
    ref = ops.depthwise5x5_relu_pointwise_mxfp8.get("reference")(*args)
    assert got.shape == ref.shape and got.is_contiguous(memory_format=torch.channels_last)
    err = (got.float() - ref.float()).abs()
    assert (err > ref.float().abs() * 2**-6 + 1e-4).float().mean() < 1e-3


def test_depthwise5x5_relu_pointwise_mxfp8_c512_uses_composite():
    # At C=512, composite (CUDA producer + W1 mxfp8_scaled_mm triton_bf16_sm90) beats fused by 1.46-1.50x on H800.
    args = _mxfp8_block_inputs(2, 512, 200, 200)
    explain = ops.depthwise5x5_relu_pointwise_mxfp8.explain(*args)
    assert explain["reference"] == "selected"
    assert explain["cuda"] != "selected"


@pytest.mark.parametrize(
    "shape",
    [
        (2, 128, 400, 400),
        (2, 192, 216, 216),
        (1, 128, 37, 53),
        (1, 192, 33, 19),
        (1, 128, 1, 1),
    ],
)
def test_depthwise5x5_relu_pointwise_int8_sm90_bit_identical(shape):
    args = _int8_block_inputs(*shape)
    assert ops.depthwise5x5_relu_pointwise_int8.explain(*args)["cuda"] == "selected"
    got = ops.depthwise5x5_relu_pointwise_int8(*args)
    ref = ops.depthwise5x5_relu_pointwise_int8.get("reference")(*args)
    assert torch.equal(got, ref)


def test_depthwise_sm90_ops_compile_without_fallback():
    x, w, b = _dw_inputs(1, 128, 24, 31)
    fn_bf16 = torch.compile(lambda *a: ops.depthwise5x5_relu.get("cuda")(*a), fullgraph=True)
    assert torch.equal(fn_bf16(x, w, b), ops.depthwise5x5_relu.get("cuda")(x, w, b))

    fn_mx = torch.compile(lambda *a: ops.depthwise5x5_relu_mxfp8.get("cuda")(*a), fullgraph=True)
    q1, s1 = fn_mx(x, w, b)
    q2, s2 = ops.depthwise5x5_relu_mxfp8.get("cuda")(x, w, b)
    assert torch.equal(q1.view(torch.uint8), q2.view(torch.uint8))
    assert torch.equal(s1.view(torch.uint8), s2.view(torch.uint8))

    mx_args = _mxfp8_block_inputs(1, 128, 24, 31)
    fn_dwpw_mx = torch.compile(lambda *a: ops.depthwise5x5_relu_pointwise_mxfp8.get("cuda")(*a), fullgraph=True)
    assert torch.equal(fn_dwpw_mx(*mx_args), ops.depthwise5x5_relu_pointwise_mxfp8.get("cuda")(*mx_args))

    i8_args = _int8_block_inputs(1, 128, 24, 31)
    fn_dwpw_i8 = torch.compile(lambda *a: ops.depthwise5x5_relu_pointwise_int8.get("cuda")(*a), fullgraph=True)
    assert torch.equal(fn_dwpw_i8(*i8_args), ops.depthwise5x5_relu_pointwise_int8.get("cuda")(*i8_args))
