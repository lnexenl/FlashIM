"""Verify custom_op-wrapped Triton resample and autotuned quantized conv ops under torch.compile."""

from __future__ import annotations

import pytest
import torch

from flashim import ops

pytestmark = pytest.mark.cuda


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.mark.parametrize("coarse_first", [False, True])
@pytest.mark.parametrize("shape_pair", [((1, 64, 32, 48), (1, 64, 16, 24)), ((1, 64, 30, 45), (1, 64, 16, 24))])
def test_upsample_concat_compile_bit_identical(coarse_first, shape_pair):
    _require_cuda()
    torch._dynamo.reset()
    f_shape, c_shape = shape_pair
    features = torch.randn(f_shape, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    coarse = torch.randn(c_shape, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)

    def fn(f, c):
        return ops.upsample_concat(f, c, coarse_first=coarse_first)

    with torch.inference_mode():
        ref = fn(features, coarse)
        got = torch.compile(fn)(features, coarse)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("shape_pair", [((1, 64, 32, 48), (1, 64, 16, 24)), ((1, 64, 30, 45), (1, 64, 16, 24))])
def test_upsample_concat_int8_compile_bit_identical(shape_pair):
    _require_cuda()
    torch._dynamo.reset()
    f_shape, c_shape = shape_pair
    features = torch.randn(f_shape, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    coarse = torch.randn(c_shape, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    scale = torch.tensor(0.05, device="cuda", dtype=torch.float32)

    def fn(f, c, s):
        return ops.upsample_concat_int8(f, c, s).values

    with torch.inference_mode():
        ref = fn(features, coarse, scale)
        got = torch.compile(fn)(features, coarse, scale)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("align_corners,out_dtype", [(False, None), (True, torch.bfloat16), (False, torch.float32)])
def test_upsample_add_compile_bit_identical(align_corners, out_dtype):
    _require_cuda()
    torch._dynamo.reset()
    coarse = torch.randn(1, 256, 16, 24, device="cuda", dtype=torch.float32).to(memory_format=torch.channels_last)
    delta = torch.randn(1, 256, 32, 48, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)

    def fn(c, d):
        return ops.upsample_add(c, d, align_corners=align_corners, out_dtype=out_dtype)

    with torch.inference_mode():
        ref = fn(coarse, delta)
        got = torch.compile(fn)(coarse, delta)
    assert torch.equal(got, ref)


def test_int8_conv2d_twice_in_compiled_graph():
    """Calling the autotuned INT8 conv twice in one graph previously hit a torch 2.11 Dynamo ListVariable assertion."""
    _require_cuda()
    torch._dynamo.reset()
    x = torch.randint(-64, 64, (1, 32, 48, 64), device="cuda", dtype=torch.int8)
    w1 = torch.randint(-64, 64, (64, 9 * 64), device="cuda", dtype=torch.int8)
    w2 = torch.randint(-64, 64, (64, 9 * 64), device="cuda", dtype=torch.int8)
    a_scale = torch.tensor(0.02, device="cuda", dtype=torch.float32)
    w_scale = torch.full((64,), 0.01, device="cuda", dtype=torch.float32)
    bias = torch.randn(64, device="cuda", dtype=torch.bfloat16)

    def fn(inp):
        h = ops.int8_conv2d(inp, w1, a_scale, w_scale, bias, 3, 3, 1, 1, 1, 1, 1, 1, relu=True, out_scale=a_scale)
        return ops.int8_conv2d(h, w2, a_scale, w_scale, bias, 3, 3, 1, 1, 1, 1, 1, 1, relu=True)

    with torch.inference_mode():
        ref = fn(x)
        got = torch.compile(fn)(x)
    assert torch.equal(got, ref)


def test_int8_conv2d_maxpool_twice_in_compiled_graph():
    _require_cuda()
    torch._dynamo.reset()
    x = torch.randint(-64, 64, (1, 32, 48, 64), device="cuda", dtype=torch.int8)
    w1 = torch.randint(-64, 64, (64, 9 * 64), device="cuda", dtype=torch.int8)
    w2 = torch.randint(-64, 64, (64, 9 * 64), device="cuda", dtype=torch.int8)
    a_scale = torch.tensor(0.02, device="cuda", dtype=torch.float32)
    w_scale = torch.full((64,), 0.01, device="cuda", dtype=torch.float32)
    bias = torch.randn(64, device="cuda", dtype=torch.bfloat16)

    def fn(inp):
        _, p1 = ops.int8_conv2d_maxpool(inp, w1, a_scale, w_scale, bias, 3, 3, 1, 1, 1, 1, 1, 1, relu=True, out_scale=a_scale)
        out2, p2 = ops.int8_conv2d_maxpool(p1, w2, a_scale, w_scale, bias, 3, 3, 1, 1, 1, 1, 1, 1, relu=True, out_scale=a_scale)
        return out2, p2

    with torch.inference_mode():
        ref_o, ref_p = fn(x)
        got_o, got_p = torch.compile(fn)(x)
    assert torch.equal(got_o, ref_o)
    assert torch.equal(got_p, ref_p)
