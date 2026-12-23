"""Non-maximum suppression ops: strict window NMS (DISK), two-round fast NMS (SuperPoint, ALIKE, ALIKED),
and 2D greedy box NMS (SuperPoint sp_v6 / OmniGlue)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision.ops
from torch import Tensor

from flashim.ops._registry import Op


def _strict_nms_mask_reference(heatmap: Tensor, window: int = 5, threshold: float | None = None) -> Tensor:
    """Boolean mask of pixels in ``heatmap`` ``[B, 1, H, W]`` strictly greater than every other pixel in their
    ``window x window`` neighbourhood (border of ``window // 2`` excluded), optionally also ``> threshold``."""
    r = window // 2
    h, w = heatmap.shape[-2:]
    if h <= 2 * r or w <= 2 * r:
        return torch.zeros_like(heatmap, dtype=torch.bool)
    centre = heatmap[..., r : h - r, r : w - r]
    keep = torch.ones_like(centre, dtype=torch.bool) if threshold is None else (centre > threshold)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy or dx:
                keep &= centre > heatmap[..., r + dy : h - r + dy, r + dx : w - r + dx]
    mask = torch.zeros_like(heatmap, dtype=torch.bool)
    mask[..., r : h - r, r : w - r] = keep
    return mask


strict_nms_mask = Op("strict_nms_mask", _strict_nms_mask_reference)


def _simple_nms_reference(scores: Tensor, radius: int) -> Tensor:
    """SuperPoint / ALIKE / ALIKED two-round fast NMS over ``[B, H, W]`` or ``[B, 1, H, W]`` score maps."""
    def max_pool(x: Tensor) -> Tensor:
        return F.max_pool2d(x, kernel_size=radius * 2 + 1, stride=1, padding=radius)

    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)


simple_nms = Op("simple_nms", _simple_nms_reference)


def _simple_nms_detect_reference(scores: Tensor, radius: int, threshold: float, border: int = 0) -> tuple:
    """``simple_nms`` plus selection: ``-1`` on the ``border``-wide image band, then the maxima ``> threshold``.

    Returns ``(scores, idx [B, H*W] int32, counts [B] int32)``: ``scores`` has the input's shape (``[B, H, W]`` or
    ``[B, 1, H, W]``) and dtype, and ``idx[b, :counts[b]]`` holds the packed ``y * W + x`` of plane ``b``'s hits.
    ``idx`` is a fixed-capacity buffer, so the slots past each count are padding; the order of the hits is
    unspecified (the CUDA impl emits them block-major, this one row-major).
    """
    nms = _simple_nms_reference(scores, radius)
    b, h, w = nms.shape[0], nms.shape[-2], nms.shape[-1]
    plane = h * w
    flat = nms.reshape(b, plane)
    top, left = min(border, h), min(border, w)
    if border > 0:
        flat[:, : top * w] = -1.0
        flat[:, plane - top * w :] = -1.0
        band = flat.reshape(b, h, w)
        band[:, :, :left] = -1.0
        band[:, :, w - left :] = -1.0
    hit = flat > threshold
    counts = hit.sum(1)
    idx = torch.zeros((b, plane), dtype=torch.int32, device=nms.device)
    for bi in range(b):
        sel = hit[bi].nonzero().flatten().to(torch.int32)
        idx[bi, : sel.numel()] = sel
    return nms.reshape(scores.shape), idx, counts.to(torch.int32)


simple_nms_detect = Op("simple_nms_detect", _simple_nms_detect_reference)


def _box_nms_2d_reference(
    scores_hw: Tensor, threshold: float, size: int = 4, iou_threshold: float = 0.1
) -> tuple[Tensor, Tensor]:
    """Greedy box NMS on a 2D pixel score map ``[H, W]`` with ``size x size`` boxes centered at each pixel.

    Filters pixels with ``scores_hw >= threshold``, forms boxes ``[y - size/2, x - size/2, y + size/2, x + size/2]``,
    and applies :func:`torchvision.ops.nms` at ``iou_threshold``. Returns ``(kpts_xy [K, 2], scores [K])`` (FP32).
    """
    ys, xs = torch.where(scores_hw >= threshold)
    if ys.numel() == 0:
        return scores_hw.new_zeros((0, 2), dtype=torch.float32), scores_hw.new_zeros((0,), dtype=torch.float32)
    vals = scores_hw[ys, xs].float()
    half = size / 2.0
    yf, xf = ys.float(), xs.float()
    boxes = torch.stack((yf - half, xf - half, yf + half, xf + half), dim=-1)
    keep = torchvision.ops.nms(boxes, vals, iou_threshold)
    kpts = torch.stack((xf[keep], yf[keep]), dim=-1)
    return kpts, vals[keep]


box_nms_2d = Op("box_nms_2d", _box_nms_2d_reference)
