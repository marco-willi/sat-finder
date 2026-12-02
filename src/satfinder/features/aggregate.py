"""Region → prototype: aggregate the patch embeddings covered by a box (ONLINE, numpy only).

A *box* is ``(x0, y0, x1, y1)`` in global pixels at the store's zoom. A degenerate box (a click:
``x1 <= x0`` or ``y1 <= y0``) selects the single patch containing ``(x0, y0)``, exactly like v1.

The prototype is the **overlap-weighted mean of the unit-normalised patch embeddings**, itself
renormalised: patches that are only partly inside the box count proportionally less, patches without
extracted features are ignored, and a few very large-norm patches cannot dominate the mean.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from satfinder.features.store import FeatureStore

Box = tuple[float, float, float, float]
MAX_BOX_PATCHES = 64  # per side; larger boxes are subsampled on a regular grid
HARD_MAX_PATCHES = 2048  # per side (~13 km at z18); beyond this a box is certainly a mistake


@dataclass(frozen=True)
class Aggregate:
    """Result of aggregating a box."""

    vector: np.ndarray  # (D,) float32, unit norm
    n_patches: int  # patches touched by the box
    valid_fraction: float  # share of the box area that had extracted features (0..1]


def box_patch_weights(box: Box, patch: int) -> tuple[int, int, np.ndarray]:
    """Overlap of ``box`` with the patch grid → ``(px0, py0, weights)``, weights ``(h, w)`` sum to 1.

    ``weights[j, i]`` is the fraction of the box area lying in patch ``(px0 + i, py0 + j)``.
    """
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:  # a point
        return int(x0 // patch), int(y0 // patch), np.ones((1, 1), dtype=np.float64)
    px0, py0 = int(x0 // patch), int(y0 // patch)
    px1, py1 = int(-(-x1 // patch)), int(-(-y1 // patch))  # exclusive
    xs = np.arange(px0, px1) * patch
    ys = np.arange(py0, py1) * patch
    ox = np.clip(np.minimum(x1, xs + patch) - np.maximum(x0, xs), 0, None)
    oy = np.clip(np.minimum(y1, ys + patch) - np.maximum(y0, ys), 0, None)
    w = np.outer(oy, ox)
    return px0, py0, w / w.sum()


def aggregate(box: Box, store: FeatureStore, max_patches: int = MAX_BOX_PATCHES) -> Aggregate:
    """Prototype vector of ``box`` (see module docstring).

    Boxes wider/taller than ``max_patches`` are *subsampled* on a regular patch grid (every
    ``stride``-th patch in both directions, with the same overlap weights), so labelling a huge
    candidate (e.g. a canal segment) costs the same as a small one. Raises ``LookupError`` if
    nothing in the box has extracted features and ``ValueError`` above ``HARD_MAX_PATCHES``.
    """
    patch = store.schema.patch_size
    px0, py0, w = box_patch_weights(box, patch)
    h, wd = w.shape
    if max(h, wd) > HARD_MAX_PATCHES:
        raise ValueError(
            f"box covers {wd}x{h} patches (> {HARD_MAX_PATCHES}); select a smaller region"
        )
    stride = max(1, -(-max(h, wd) // max_patches))
    rows = []
    oks = []
    invs = []
    for j in range(0, h, stride):  # one thin strip per sampled row keeps memory small
        f, ok = store.read_patches(px0, py0 + j, px0 + wd, py0 + j + 1)
        inv = store.read_inv_norms(px0, py0 + j, px0 + wd, py0 + j + 1)
        rows.append(f[0, ::stride])
        oks.append(ok[0, ::stride])
        invs.append(inv[0, ::stride])
    feats, ok, inv = np.stack(rows), np.stack(oks), np.stack(invs)
    w = w[::stride, ::stride]
    valid = ok & (inv > 0)
    w_valid = np.where(valid, w, 0.0)
    total = float(w_valid.sum())
    if total <= 0:
        raise LookupError(f"no features inside box {tuple(round(v, 1) for v in box)}")
    unit = store.unit_vectors(feats, inv)
    v = np.einsum("hw,hwd->d", w_valid.astype(np.float32), unit) / total
    v /= np.linalg.norm(v) + 1e-8
    return Aggregate(v.astype(np.float32), n_patches=h * wd, valid_fraction=total / float(w.sum()))


def aggregate_patches(patches: Sequence[tuple[int, int]], store: FeatureStore) -> Aggregate:
    """Prototype of an explicit set of patches (uniform weights): used for labelled candidates, whose
    hit region is irregular, so a bounding box would mix in background."""
    if len(patches) == 0:
        raise LookupError("empty patch set")
    xy = np.asarray(patches, dtype=np.int64)
    feats, ok, inv = store.gather(xy[:, 0], xy[:, 1])
    if not ok.any():
        raise LookupError("no features at any of the given patches")
    acc = store.unit_vectors(feats[ok], inv[ok]).sum(axis=0)
    acc /= np.linalg.norm(acc) + 1e-8
    return Aggregate(acc, n_patches=len(patches), valid_fraction=float(ok.mean()))


def vector_for(
    box: Box,
    patches: Sequence[tuple[int, int]] | None,
    store: FeatureStore,
    max_patches: int = MAX_BOX_PATCHES,
) -> np.ndarray:
    """Prototype of one labelled example: its patch set if it has one, else its box."""
    if patches:
        return aggregate_patches(patches, store).vector
    return aggregate(box, store, max_patches).vector


def aggregate_many(
    boxes: list[Box], store: FeatureStore, max_patches: int = MAX_BOX_PATCHES
) -> list[np.ndarray]:
    """Prototype vectors of several boxes (each as in :func:`aggregate`)."""
    return [aggregate(b, store, max_patches).vector for b in boxes]
