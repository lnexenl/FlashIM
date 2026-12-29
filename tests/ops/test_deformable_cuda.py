"""Correctness tests for the CUDA C++ ``deformable_attention`` kernel against the torch reference."""

from __future__ import annotations

import pytest
import torch

from flashim import ops

pytestmark = pytest.mark.cuda

DEV = torch.device("cuda")


def _make_inputs(
    *,
    batch: int = 2,
    shapes: tuple[tuple[int, int], ...] = ((16, 20), (8, 10), (4, 5)),
    queries: int | None = None,
    heads: int = 8,
    points: int = 8,
    dim: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    strided_proj: bool = False,
    oob_scale: float = 1.2,
    seed: int = 0,
):
    torch.manual_seed(seed)
    tokens = sum(h * w for h, w in shapes)
    lq = tokens if queries is None else queries
    levels = len(shapes)
    value = torch.randn(batch, tokens, heads, dim, device=DEV, dtype=dtype)
    if strided_proj:
        proj = torch.randn(batch, lq, heads * levels * points * 3, device=DEV, dtype=dtype)
        split = heads * levels * points * 2
        offsets = (proj[..., :split] * 3.0).view(batch, lq, heads, levels, points, 2)
        logits = proj[..., split:].view(batch, lq, heads, levels, points)
    else:
        offsets = torch.randn(batch, lq, heads, levels, points, 2, device=DEV, dtype=dtype) * 3.0
        logits = torch.randn(batch, lq, heads, levels, points, device=DEV, dtype=dtype)
    reference = torch.rand(batch, lq, 2, device=DEV, dtype=torch.float32) * oob_scale - (oob_scale - 1.0) / 2.0
    return value, offsets, logits, reference, shapes


@pytest.mark.parametrize("softmax", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("strided_proj", [False, True])
def test_deformable_cuda_matches_reference(softmax, dtype, strided_proj):
    value, offsets, logits, reference, shapes = _make_inputs(dtype=dtype, strided_proj=strided_proj)
    weights = logits if softmax else torch.softmax(logits.float().flatten(-2), -1).view_as(logits)
    ops.reset_call_counts()
    cuda_fn = ops.deformable_attention.get("cuda")
    ref_fn = ops.deformable_attention.get("reference")
    fast = cuda_fn(value, offsets, weights, reference, shapes, softmax=softmax)
    ref = ref_fn(value, offsets, weights, reference, shapes, softmax=softmax)
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(fast.float(), ref.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dim", [16, 32, 64, 128])
def test_deformable_cuda_head_dims_bf16(dim):
    value, offsets, logits, reference, shapes = _make_inputs(
        batch=1, shapes=((12, 16), (6, 8)), queries=77, heads=4, points=8, dim=dim, dtype=torch.bfloat16
    )
    fast = ops.deformable_attention.get("cuda")(value, offsets, logits, reference, shapes, softmax=True)
    ref = ops.deformable_attention.get("reference")(value, offsets, logits, reference, shapes, softmax=True)
    torch.testing.assert_close(fast.float(), ref.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "shapes,queries,heads,points",
    [
        (((1, 1),), 1, 1, 1),
        (((7, 9), (3, 5)), 13, 3, 3),
        (((17, 19), (9, 10), (5, 5)), 31, 5, 5),
        (((32, 48), (16, 24), (8, 12), (4, 6), (2, 3)), None, 8, 8),  # RDD-like L=5, P=8
        (((28, 37), (14, 19), (7, 10), (4, 5)), None, 8, 8),  # TraqPoint-like L=4, P=8
    ],
)
def test_deformable_cuda_odd_and_model_shapes(shapes, queries, heads, points):
    value, offsets, logits, reference, shapes = _make_inputs(
        batch=1, shapes=shapes, queries=queries, heads=heads, points=points, dim=32, dtype=torch.bfloat16
    )
    fast = ops.deformable_attention.get("cuda")(value, offsets, logits, reference, shapes, softmax=True)
    ref = ops.deformable_attention.get("reference")(value, offsets, logits, reference, shapes, softmax=True)
    torch.testing.assert_close(fast.float(), ref.float(), atol=1e-2, rtol=1e-2)


def test_deformable_cuda_all_oob_and_boundary():
    value, offsets, logits, reference, shapes = _make_inputs(
        batch=1, shapes=((8, 8), (4, 4)), queries=33, heads=4, points=8, dim=32, dtype=torch.bfloat16, oob_scale=4.0
    )
    # Force some queries completely out-of-bounds
    reference[:, :5, :] = 10.0
    reference[:, 5:10, :] = -10.0
    fast = ops.deformable_attention.get("cuda")(value, offsets, logits, reference, shapes, softmax=True)
    ref = ops.deformable_attention.get("reference")(value, offsets, logits, reference, shapes, softmax=True)
    torch.testing.assert_close(fast.float(), ref.float(), atol=1e-2, rtol=1e-2)
    assert (fast[:, :10] == 0).all()


def test_deformable_cuda_dispatch_and_explain():
    value, offsets, logits, reference, shapes = _make_inputs(
        batch=1, shapes=((24, 32), (12, 16), (6, 8), (3, 4)), heads=8, points=8, dim=32, dtype=torch.bfloat16, strided_proj=True
    )
    explanation = ops.deformable_attention.explain(value, offsets, logits, reference, shapes, softmax=True)
    assert "cuda" in explanation
    ops.reset_call_counts()
    _ = ops.deformable_attention(value, offsets, logits, reference, shapes, softmax=True)
    assert ops.call_counts()["deformable_attention"] == {"cuda": 1}


def test_deformable_cuda_graph_replay():
    value, offsets, logits, reference, shapes = _make_inputs(
        batch=1, shapes=((24, 32), (12, 16), (6, 8), (3, 4)), heads=8, points=8, dim=32, dtype=torch.bfloat16, strided_proj=True
    )
    # Warmup before capture
    ref = ops.deformable_attention(value, offsets, logits, reference, shapes, softmax=True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = ops.deformable_attention(value, offsets, logits, reference, shapes, softmax=True)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_deformable_cuda_torch_compile():
    value, offsets, logits, reference, shapes = _make_inputs(
        batch=1, shapes=((16, 20), (8, 10), (4, 5)), heads=8, points=8, dim=32, dtype=torch.bfloat16, strided_proj=True
    )
    compiled = torch.compile(lambda *a: ops.deformable_attention(*a, shapes, softmax=True), fullgraph=True)
    with torch.inference_mode():
        out = compiled(value, offsets, logits, reference)
        ref = ops.deformable_attention.get("reference")(value, offsets, logits, reference, shapes, softmax=True)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
