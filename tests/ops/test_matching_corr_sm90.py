"""Correctness, dispatch, and torch.compile custom_op tests for sm_90 matching/correlation/density kernels."""

from __future__ import annotations

import pytest
import torch

from flashim import ops

pytestmark = pytest.mark.cuda
DEV = "cuda"


# -- dual_softmax_mutual CUDA C++ ------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (5, 1), (17, 513), (65, 63), (257, 515), (2048, 2048)])
@pytest.mark.parametrize("scale", [1.0, 30.0])
@pytest.mark.parametrize("biased", [False, True])
def test_dual_softmax_cuda_matches_reference(shape, scale, biased):
    if torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("sm_90+ registration")
    torch.manual_seed(0)
    rows, cols = shape
    sim = torch.randn(rows, cols, device=DEV, dtype=torch.float32) * scale
    bias = (-torch.rand(rows, device=DEV), -torch.rand(cols, device=DEV)) if biased else (None, None)
    lc, idx, mut = ops.dual_softmax_mutual.get("cuda")(sim, *bias)
    rc, ridx, rmut = ops.dual_softmax_mutual.get("reference")(sim, *bias)
    assert idx.dtype == torch.int64 and mut.dtype == torch.bool and lc.dtype == torch.float32
    assert torch.equal(idx, ridx)
    assert torch.equal(mut, rmut)
    assert (lc - rc).abs().max().item() <= 1e-4 * max(1.0, scale)


def test_dual_softmax_cuda_overflow_and_dispatch():
    if torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("sm_90+ registration")
    sim = torch.full((40, 50), 200.0, device=DEV)
    sim[3, 7] = 300.0
    lc, idx, mut = ops.dual_softmax_mutual.get("cuda")(sim)
    rc, _, _ = ops.dual_softmax_mutual.get("reference")(sim)
    assert torch.isfinite(lc).all()
    assert idx[3] == 7 and mut[3]
    assert (lc - rc).abs().max().item() <= 1e-3

    # Large matrix selects cuda; small matrix stays on triton
    big = torch.randn(2048, 2048, device=DEV, dtype=torch.float32)
    assert ops.dual_softmax_mutual.explain(big)["cuda"] == "selected"
    small = torch.randn(300, 200, device=DEV, dtype=torch.float32)
    assert ops.dual_softmax_mutual.explain(small)["triton"] == "selected"


def test_dual_softmax_cuda_compile_fake():
    if torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("sm_90+ registration")
    torch._dynamo.reset()
    sim = torch.randn(2048, 2048, device=DEV, dtype=torch.float32)
    rb = -torch.rand(2048, device=DEV)
    cb = -torch.rand(2048, device=DEV)

    def fn(s, r, c):
        return ops.dual_softmax_mutual(s, r, c)

    with torch.inference_mode():
        ref = fn(sim, rb, cb)
        got = torch.compile(fn)(sim, rb, cb)
    assert torch.equal(got[0], ref[0])
    assert torch.equal(got[1], ref[1])
    assert torch.equal(got[2], ref[2])


# -- local_corr CUDA C++ ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "channels,hw,radius",
    [
        (48, (31, 43), 1),
        (48, (400, 400), 1),
        (192, (37, 45), 3),
        (192, (200, 200), 3),
        (256, (100, 100), 2),
        (512, (96, 96), 3),
    ],
)
@pytest.mark.parametrize("layout", ["channels_last", "nchw"])
def test_local_corr_cuda_matches_reference(channels, hw, radius, layout):
    torch.manual_seed(4)
    if layout == "channels_last":
        f0 = torch.randn(1, *hw, channels, device=DEV).permute(0, 3, 1, 2)
        f1 = torch.randn(1, *hw, channels, device=DEV).permute(0, 3, 1, 2)
        warp = (torch.rand(1, 2, *hw, device=DEV) * 2.2 - 1.1).permute(0, 2, 3, 1)
    else:
        f0 = torch.randn(1, channels, *hw, device=DEV)
        f1 = torch.randn_like(f0)
        warp = torch.rand(1, *hw, 2, device=DEV) * 2.2 - 1.1
    got = ops.local_corr.get("cuda")(f0, f1, warp, radius)
    ref = ops.local_corr.get("triton")(f0, f1, warp, radius)
    assert got.shape == ref.shape and got.dtype == torch.float32 and got.is_contiguous()
    assert (got - ref).abs().max().item() < 1e-5
    if hw[0] * hw[1] >= 8192:
        assert ops.local_corr.explain(f0, f1, warp, radius)["cuda"] == "selected"


def test_local_corr_cuda_compile_fake():
    torch._dynamo.reset()
    f0 = torch.randn(1, 192, 100, 100, device=DEV).to(memory_format=torch.channels_last)
    f1 = torch.randn(1, 192, 100, 100, device=DEV).to(memory_format=torch.channels_last)
    warp = torch.rand(1, 100, 100, 2, device=DEV) * 1.6 - 0.8

    def fn(a, b, w):
        return ops.local_corr(a, b, w, 3)

    with torch.inference_mode():
        ref = fn(f0, f1, warp)
        got = torch.compile(fn)(f0, f1, warp)
    assert torch.equal(got, ref)


# -- kde_density CUDA C++ --------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(4096, 4), (4097, 4), (20000, 4), (2, 4096, 4)])
def test_kde_density_cuda_matches_triton(shape):
    torch.manual_seed(0)
    x = torch.rand(shape, device=DEV, dtype=torch.float32) * 2 - 1
    assert ops.kde_density.explain(x, 0.1)["cuda"] == "selected"
    got = ops.kde_density.get("cuda")(x, 0.1)
    ref = ops.kde_density.get("triton")(x, 0.1)
    assert got.shape == ref.shape and got.dtype == torch.float16
    assert (got.float() - ref.float()).abs().max().item() < 1e-2


def test_kde_density_small_stays_on_triton():
    x = torch.rand(513, 4, device=DEV, dtype=torch.float32) * 2 - 1
    assert ops.kde_density.explain(x, 0.1)["triton"] == "selected"


def test_kde_density_cuda_compile_fake():
    torch._dynamo.reset()
    x = torch.rand(4096, 4, device=DEV, dtype=torch.float32) * 2 - 1

    def fn(t):
        return ops.kde_density(t, 0.1)

    with torch.inference_mode():
        ref = fn(x)
        got = torch.compile(fn)(x)
    assert torch.equal(got, ref)


# -- reciprocal_nn CUDA C++ (exact pass2 pruning) --------------------------------------------------------


@pytest.mark.parametrize("n1,n2", [(1, 1), (17, 31), (1024, 900), (4096, 4096)])
def test_reciprocal_nn_cuda_bit_identical_to_reference(n1, n2):
    torch.manual_seed(0)
    p1 = torch.randn(n1, 3, device=DEV, dtype=torch.float32)
    p2 = torch.randn(n2, 3, device=DEV, dtype=torch.float32)
    assert ops.reciprocal_nn.explain(p1, p2)["cuda"] == "selected"
    c1, c2 = ops.reciprocal_nn.get("cuda")(p1, p2)
    r1, r2 = ops.reciprocal_nn.get("reference")(p1, p2)
    assert torch.equal(c1, r1) and torch.equal(c2, r2)


# -- fast_reciprocal_nn & tiny_roma_corr_pos_embed -------------------------------------------------------


def test_fast_reciprocal_nn_real_shape_bit_identical():
    torch.manual_seed(0)
    base = torch.randn(1, 24, 16, 16, device=DEV)
    d1 = torch.nn.functional.normalize(
        torch.nn.functional.interpolate(base, size=(128, 128), mode="bilinear", align_corners=False)[0].permute(1, 2, 0),
        dim=-1,
    ).half().contiguous()
    d2 = torch.nn.functional.normalize(
        torch.nn.functional.interpolate(base, size=(120, 128), mode="bilinear", align_corners=False)[0].permute(1, 2, 0),
        dim=-1,
    ).half().contiguous()
    assert ops.fast_reciprocal_nn.explain(d1, d2)["triton"] == "selected"
    t1, t2 = ops.fast_reciprocal_nn.get("triton")(d1, d2)
    r1, r2 = ops.fast_reciprocal_nn.get("reference")(d1, d2)
    assert torch.equal(t1, r1) and torch.equal(t2, r2)


@pytest.mark.parametrize("exact", [False, True])
def test_tiny_roma_corr_pos_embed_real_shape(exact):
    torch.manual_seed(0)
    f0 = torch.randn(1, 64, 148, 200, device=DEV, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    f1 = torch.randn(1, 64, 144, 200, device=DEV, dtype=torch.bfloat16).to(memory_format=torch.channels_last)
    assert ops.tiny_roma_corr_pos_embed.explain(f0, f1, exact)["triton"] == "selected"
    got = ops.tiny_roma_corr_pos_embed.get("triton")(f0, f1, exact)
    ref = ops.tiny_roma_corr_pos_embed.get("reference")(f0.float(), f1.float(), exact)
    assert (got - ref).abs().max().item() < 1e-4
