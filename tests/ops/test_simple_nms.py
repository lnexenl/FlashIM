"""Correctness tests for ``ops.simple_nms`` / ``ops.simple_nms_detect`` (CUDA C++ shared-memory separable NMS)."""

from __future__ import annotations

import pytest
import torch

from flashim import ops

pytestmark = pytest.mark.cuda
DEV = "cuda"


def _scores(shape: tuple[int, ...]) -> torch.Tensor:
    torch.manual_seed(0)
    scores = torch.sigmoid(torch.randn(shape, device=DEV, dtype=torch.float32) * 2.0)
    # Plant plateaus / ties to stress exact equality semantics across both NMS rounds.
    if shape[-2] >= 12 and shape[-1] >= 12:
        scores[..., 4:9, 4:9] = 0.99
    return scores


@pytest.mark.parametrize("radius", [2, 4])
@pytest.mark.parametrize("shape", [(1, 1, 7, 9), (1, 1, 37, 45), (1, 856, 1200), (2, 1, 130, 173)])
def test_simple_nms_cuda_bit_identical(radius, shape):
    scores = _scores(shape)
    assert ops.simple_nms.explain(scores, radius)["cuda"] == "selected"
    fast = ops.simple_nms.get("cuda")(scores, radius)
    ref = ops.simple_nms.get("reference")(scores, radius)
    assert torch.equal(fast, ref)


@pytest.mark.parametrize("radius", [2, 4])
@pytest.mark.parametrize("border", [0, 2])
@pytest.mark.parametrize("shape", [(1, 1, 7, 9), (1, 1, 37, 45), (1, 896, 1200), (2, 1, 130, 173)])
def test_simple_nms_detect_identical(radius, border, shape):
    scores = _scores(shape)
    threshold = 0.005
    args = (scores, radius, threshold, border)
    assert ops.simple_nms_detect.explain(*args)["cuda"] == "selected"
    fast, f_idx, f_n = ops.simple_nms_detect.get("cuda")(*args)
    ref, r_idx, r_n = ops.simple_nms_detect.get("reference")(*args)

    assert torch.equal(fast, ref)
    assert torch.equal(f_n, r_n)
    flat_w = shape[-1]
    for b in range(shape[0]):
        n = int(f_n[b])
        got = f_idx[b, :n]
        want = r_idx[b, : int(r_n[b])]
        # The hit order is unspecified (block-major here, row-major in the reference): compare the sets, plus the
        # gathered scores and the decoded coordinates so a permutation with a wrong pixel cannot pass.
        got_sorted, order = torch.sort(got)
        assert torch.equal(got_sorted, torch.sort(want).values)
        assert torch.equal(fast[b].reshape(-1)[got_sorted], fast[b].reshape(-1)[torch.sort(want).values])
        assert torch.equal(order, torch.argsort(got))
        assert bool(((0 <= got_sorted) & (got_sorted < fast[b].numel())).all())
        ys, xs = got_sorted // flat_w, got_sorted % flat_w
        if border:
            assert bool(
                (
                    (ys >= border) & (ys < shape[-2] - border) & (xs >= border) & (xs < flat_w - border)
                ).all()
            )
        assert torch.equal(ref[b].reshape(-1)[got_sorted], fast[b].reshape(-1)[got_sorted])
