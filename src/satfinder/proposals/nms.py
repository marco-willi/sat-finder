"""Ranking, exclusion of already-labelled locations and spatial non-maximum suppression (ONLINE)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from satfinder.proposals.base import Candidate

Box = tuple[float, float, float, float]


def intersects(a: Box, b: Box) -> bool:
    """True if the two boxes overlap with positive area."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def iou(a: Box, b: Box) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def rank(cands: Iterable[Candidate]) -> list[Candidate]:
    """Best first by ``score``; ties broken by id so results are deterministic."""
    return sorted(cands, key=lambda c: (-c.score, c.id))


def exclude_labeled(cands: Iterable[Candidate], labeled: Sequence[Box]) -> list[Candidate]:
    """Drop candidates whose *hit region* overlaps a labelled box (any label: positive, negative or
    uncertain), so a labelled object is never proposed again. The tight hit bbox is used, not the
    expanded display box, so a neighbouring object is not hidden by someone else's padding."""
    cands = list(cands)
    if not cands or not labeled:
        return cands
    t = np.array([(c.px0, c.py0, c.px1, c.py1) for c in cands], np.float64) * 16.0
    b = np.asarray(labeled, np.float64)
    hit = (
        (t[:, None, 0] < b[None, :, 2])
        & (b[None, :, 0] < t[:, None, 2])
        & (t[:, None, 1] < b[None, :, 3])
        & (b[None, :, 1] < t[:, None, 3])
    ).any(axis=1)
    return [c for c, h in zip(cands, hit.tolist(), strict=True) if not h]


def nms(
    cands: Iterable[Candidate],
    min_distance_px: float = 48.0,
    iou_thr: float = 0.3,
    k: int | None = None,
) -> list[Candidate]:
    """Greedy NMS by score: keep a candidate unless its centroid is closer than ``min_distance_px``
    to an already kept one, or its box overlaps a kept box with IoU > ``iou_thr``."""
    return nms_ranked(rank(cands), min_distance_px, iou_thr, k)


def nms_ranked(
    ranked: Iterable[Candidate],
    min_distance_px: float = 48.0,
    iou_thr: float = 0.3,
    k: int | None = None,
) -> list[Candidate]:
    """:func:`nms` on candidates that are already best first; stops consuming after ``k``."""
    kept: list[Candidate] = []
    for c in ranked:
        if any(
            math.hypot(c.cx - o.cx, c.cy - o.cy) < min_distance_px or iou(c.box, o.box) > iou_thr
            for o in kept
        ):
            continue
        kept.append(c)
        if k is not None and len(kept) >= k:
            break
    return kept


def select(
    cands: Iterable[Candidate],
    labeled: Sequence[Box] = (),
    *,
    k: int = 100,
    min_distance_px: float = 48.0,
    iou_thr: float = 0.3,
) -> list[Candidate]:
    """Full post-processing: drop labelled locations → rank → NMS → top ``k``."""
    return nms(exclude_labeled(cands, labeled), min_distance_px, iou_thr, k)
