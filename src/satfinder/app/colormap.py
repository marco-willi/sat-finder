"""Heatmap colours, identical to v1 (``satfinder.v1.visualization``; not imported: v1 pulls in torch).

Blue (low) -> light purple (0.5) -> red (high), fully opaque; the overlay's opacity is set by the viewer
(default 0.6 as in v1). Cosine scores are min-max scaled to ``[0, 1]`` first, as v1 did over its whole
image (here: over the valid patches of the requested view); classifier probabilities are already in
``[0, 1]`` and are shown as they are.
"""

from __future__ import annotations

import numpy as np

DEFAULT_OPACITY = 0.6  # v1: DEFAULT_HEATMAP_OPACITY


def v1_colormap(t: np.ndarray) -> np.ndarray:
    """``(h, w)`` floats in ``[0, 1]`` -> ``(h, w, 4)`` uint8 RGBA, the exact v1 formula (incl. its
    truncating ``astype``)."""
    t = np.asarray(t)  # keep the dtype: v1 computed in float32
    rgba = np.zeros((*t.shape, 4), np.uint8)
    rgba[..., 0] = np.where(t < 0.5, (t * 2 * 200).astype(np.uint8), (200 + (t - 0.5) * 2 * 55).astype(np.uint8))  # fmt: skip
    rgba[..., 1] = np.where(t < 0.5, (t * 2 * 150).astype(np.uint8), ((1 - t) * 2 * 150).astype(np.uint8))  # fmt: skip
    rgba[..., 2] = np.where(t < 0.5, 255, ((1 - t) * 2 * 255).astype(np.uint8))
    rgba[..., 3] = 255
    return rgba


def minmax(s: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, float, float]:
    """v1 scaling: ``(s - min) / (max - min)`` over the valid entries (all zeros if constant)."""
    vals = s[ok]
    if vals.size == 0:
        return np.zeros(s.shape, np.float32), float("nan"), float("nan")
    lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        return np.zeros(s.shape, np.float32), lo, hi
    t = (np.nan_to_num(s, nan=lo) - lo) / (hi - lo)
    return np.clip(t, 0, 1).astype(np.float32), lo, hi


def render(s: np.ndarray, ok: np.ndarray, probability: bool) -> tuple[np.ndarray, float, float]:
    """Scores -> RGBA heatmap (transparent where ``ok`` is False) and the score range shown."""
    if probability:
        t, lo, hi = np.clip(np.nan_to_num(s, nan=0.0), 0, 1).astype(np.float32), 0.0, 1.0
    else:
        t, lo, hi = minmax(s, ok)
    rgba = v1_colormap(t)
    rgba[..., 3] = np.where(ok, 255, 0).astype(np.uint8)
    return rgba, lo, hi
