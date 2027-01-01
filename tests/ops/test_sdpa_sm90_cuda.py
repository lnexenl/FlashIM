"""Tests for Hopper sm_90a WGMMA SDPA (``flashim/backends/cuda/csrc/sdpa_sm90.cu``)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flashim import ops
from flashim.platforms import Feature, platform_for

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not platform_for("cuda").supports(Feature.WGMMA, Feature.NVCC),
        reason="requires Hopper sm_90a (WGMMA + NVCC)",
    ),
]
DEV = "cuda"


def _ref_fp32(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None) -> torch.Tensor:
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=scale)


def _check_close(got: torch.Tensor, want_fp32: torch.Tensor, dtype: torch.dtype) -> None:
    assert got.shape == want_fp32.shape and got.dtype == dtype
    assert torch.isfinite(got).all(), "output contains NaN or Inf"
    diff = (got.float() - want_fp32).abs()
    max_err = diff.max().item()
    rel_err = (diff.norm() / want_fp32.norm().clamp_min(1e-6)).item()
    if dtype == torch.bfloat16:
        assert max_err < 2.5e-2 and rel_err < 1e-2, f"BF16 mismatch: max={max_err:.5f}, rel={rel_err:.5f}"
    else:
        assert max_err < 5e-3 and rel_err < 2e-3, f"FP16 mismatch: max={max_err:.5f}, rel={rel_err:.5f}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1, 64),
        (1, 2, 7, 64),
        (1, 2, 63, 64),
        (1, 2, 64, 64),
        (1, 2, 65, 64),
        (1, 2, 127, 64),
        (1, 2, 128, 64),
        (1, 2, 129, 64),
        (1, 2, 255, 64),
        (1, 4, 736, 64),
        (1, 16, 768, 64),
        (1, 4, 2402, 64),
        (2, 12, 2500, 64),
        (1, 16, 2505, 64),
        (1, 4, 3202, 64),
        (1, 4, 4096, 64),
        (1, 16, 5377, 64),
    ],
)
def test_sdpa_sm90_self_attention_shapes(shape, dtype):
    torch.manual_seed(0)
    b, h, n, d = shape
    q = torch.randn(b, h, n, d, device=DEV, dtype=dtype)
    k = torch.randn(b, h, n, d, device=DEV, dtype=dtype)
    v = torch.randn(b, h, n, d, device=DEV, dtype=dtype)
    with torch.inference_mode():
        got = ops.sdpa.get("cuda_sm90")(q, k, v)
        ref = _ref_fp32(q, k, v)
    _check_close(got, ref, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "sq,sk",
    [
        (1, 128),
        (128, 1),
        (65, 130),
        (130, 65),
        (257, 513),
        (1000, 736),
        (736, 1000),
        (2505, 1234),
    ],
)
def test_sdpa_sm90_cross_attention(sq, sk, dtype):
    torch.manual_seed(1)
    q = torch.randn(2, 4, sq, 64, device=DEV, dtype=dtype)
    k = torch.randn(2, 4, sk, 64, device=DEV, dtype=dtype)
    v = torch.randn(2, 4, sk, 64, device=DEV, dtype=dtype)
    with torch.inference_mode():
        got = ops.sdpa.get("cuda_sm90")(q, k, v)
        ref = _ref_fp32(q, k, v)
    _check_close(got, ref, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sdpa_sm90_strided_qkv_views(dtype):
    """Non-contiguous views produced by ``qkv.reshape(B, N, 3, H, D).unbind(2)`` + transpose."""
    torch.manual_seed(2)
    qkv = torch.randn(2, 517, 3, 8, 64, device=DEV, dtype=dtype)
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
    assert not q.is_contiguous()
    with torch.inference_mode():
        got = ops.sdpa.get("cuda_sm90")(q, k, v)
        ref = _ref_fp32(q, k, v)
    _check_close(got, ref, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale", [0.05, 0.25])
def test_sdpa_sm90_custom_scale(dtype, scale):
    from flashim.backends.cuda.attention_sdpa import sdpa_sm90

    torch.manual_seed(3)
    q = torch.randn(1, 4, 300, 64, device=DEV, dtype=dtype)
    k = torch.randn(1, 4, 350, 64, device=DEV, dtype=dtype)
    v = torch.randn(1, 4, 350, 64, device=DEV, dtype=dtype)
    with torch.inference_mode():
        got = sdpa_sm90(q, k, v, scale=scale)
        ref = _ref_fp32(q, k, v, scale=scale)
    _check_close(got, ref, dtype)


def test_sdpa_sm90_cuda_graph_replay():
    torch.manual_seed(4)
    q = torch.randn(1, 8, 517, 64, device=DEV, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    fn = ops.sdpa.get("cuda_sm90")
    with torch.inference_mode():
        # Warmup outside capture
        eager = fn(q, k, v)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn(q, k, v)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
        # Mutate inputs and replay
        q.copy_(torch.randn_like(q))
        k.copy_(torch.randn_like(k))
        v.copy_(torch.randn_like(v))
        expected = fn(q, k, v)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, expected)


def test_sdpa_sm90_torch_compile():
    torch.manual_seed(5)
    q = torch.randn(1, 8, 517, 64, device=DEV, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    compiled = torch.compile(lambda a, b, c: ops.sdpa.get("cuda_sm90")(a, b, c), fullgraph=True)
    with torch.inference_mode():
        got = compiled(q, k, v)
        eager = ops.sdpa.get("cuda_sm90")(q, k, v)
    assert torch.equal(got, eager)


def test_sdpa_sm90_dispatch_explain_and_call_counts():
    torch.manual_seed(6)
    with torch.inference_mode():
        # Winning non-multiple-of-128 and short shapes select cuda_sm90
        for shape, dt in [((1, 16, 2505, 64), torch.bfloat16), ((1, 16, 5377, 64), torch.bfloat16),
                          ((1, 16, 768, 64), torch.float16)]:
            q = torch.randn(*shape, device=DEV, dtype=dt)
            k, v = torch.randn_like(q), torch.randn_like(q)
            explained = ops.sdpa.explain(q, k, v)
            assert explained["cuda_sm90"] == "selected", f"unexpected explain for {shape}: {explained}"
            ops.reset_call_counts()
            _ = ops.sdpa(q, k, v)
            assert ops.call_counts()["sdpa"] == {"cuda_sm90": 1}

        # Large exact-multiple-of-128 shapes (e.g. 4096) defer to cuDNN reference
        q4k = torch.randn(2, 8, 4096, 64, device=DEV, dtype=torch.bfloat16)
        explained_4k = ops.sdpa.explain(q4k, q4k, q4k)
        assert explained_4k["reference"] == "selected", f"expected reference for 4096: {explained_4k}"
