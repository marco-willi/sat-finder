"""Positional subspace of DINOv3 features, INSID3-style (OFFLINE: runs the backbone).

Cuttano et al., *INSID3: Training-Free In-Context Segmentation with DINOv3* (CVPR 2026,
arXiv:2603.28480) observe that DINOv3 patch features carry a component that depends on the patch's
*position in the input* and estimate it from an image without content: its features differ between
positions only through position. Algorithm (paper §3 + reference code ``visinf/insid3``, Apache-2.0,
read for cross-checking only; see ``docs/insid3.md``):

1. run one low-content image (reference code: a black image; paper: Gaussian noise) through the frozen
   backbone at the inference resolution → features ``F (P, D)`` of the last layer;
2. L2-normalise each patch feature, centre every channel across the ``P`` positions;
3. SVD; the top-``s`` left singular vectors (channel directions) ``B (D, s)`` span the positional
   subspace;
4. debias every feature with ``x (I − B Bᵀ)`` and re-normalise (the projection itself is the online
   :class:`satfinder.features.codecs.stages.Debias` transform).

Here the "inference resolution" is our extraction window (512 px), and the stored features are only its
central 256 px core, so the basis can be estimated from all window positions (as the paper) or from the
core positions only.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch

from satfinder.features.model import Backbone

Kind = Literal["black", "gray", "noise", "hgrad", "vgrad"]


def low_content_input(bb: Backbone, kind: Kind, size: int, seed: int = 0) -> torch.Tensor:
    """``(1, 3, size, size)`` normalised model input without image content."""
    if kind == "noise":  # paper: I ~ N(0, 1) directly in the (normalised) input space
        g = torch.Generator().manual_seed(seed)
        return torch.randn(1, 3, size, size, generator=g).to(bb.device)
    img = np.zeros((1, size, size, 3), np.uint8)  # reference code: zeros before normalisation
    if kind == "gray":
        img[:] = 128
    elif kind == "hgrad":
        img[:] = np.linspace(0, 255, size, dtype=np.uint8)[None, None, :, None]
    elif kind == "vgrad":
        img[:] = np.linspace(0, 255, size, dtype=np.uint8)[None, :, None, None]
    return bb.preprocess(img)


def positional_basis(
    bb: Backbone,
    kinds: tuple[Kind, ...] = ("black",),
    positions: Literal["window", "core"] = "window",
) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal channel directions ``U (D, r)`` sorted by singular value, and the values ``(r,)``.

    ``positions="core"``: only the central ``core_px`` region of the window (the patches we store)."""
    s = bb.schema
    mats = []
    for i, kind in enumerate(kinds):
        f = bb(low_content_input(bb, kind, s.window_px, seed=i))[0]  # (g, g, D)
        if positions == "core":
            m = s.margin_px // s.patch_size
            f = f[m : f.shape[0] - m, m : f.shape[1] - m]
        e = f.reshape(-1, f.shape[-1])
        e = e / e.norm(dim=1, keepdim=True).clamp_min(1e-12)
        e = e - e.mean(dim=0, keepdim=True)  # centre every channel across positions
        mats.append(e.T)  # (D, P)
    u, sv, _ = torch.linalg.svd(torch.cat(mats, dim=1).double(), full_matrices=False)
    return u.float().cpu().numpy(), sv.float().cpu().numpy()


def captured_energy(
    basis: np.ndarray, pattern: np.ndarray, ranks: tuple[int, ...]
) -> dict[int, float]:
    """Share of the energy of ``pattern (P, D)`` (e.g. measured positional means) inside the span of
    the first ``s`` columns of ``basis``, for each ``s`` in ``ranks``."""
    tot = float((pattern**2).sum())
    out = {}
    for r in ranks:
        b = basis[:, :r]
        out[r] = float(((pattern @ b) ** 2).sum() / tot)
    return out


def empirical_positional_basis(
    store, blocks: list[tuple[int, int]], n_tiles: int = 3000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Positional directions measured from *real* features (our variant, not in INSID3).

    Every stored tile is the core of its own extraction window, so a patch's position inside its tile
    *is* its position in the model input. Average the search-space unit vectors per position over
    ``n_tiles`` random tiles of ``blocks`` (pass the blocks outside the evaluation area), centre the
    ``(positions, D)`` mean matrix, SVD → right singular vectors ``U (D, r)`` and singular values.
    Content averages out; what is left is the positional component."""
    rng = np.random.default_rng(seed)
    k = store.n // store.schema.block_tiles  # patches per tile edge
    acc = np.zeros((k * k, store.schema.dim), np.float64)
    count = 0
    while count < n_tiles:
        b = blocks[int(rng.integers(len(blocks)))]
        ty, tx = (int(v) for v in rng.integers(0, store.schema.block_tiles, 2))
        if not store.valid_tiles(*b)[ty, tx]:
            continue
        sl = (slice(ty * k, (ty + 1) * k), slice(tx * k, (tx + 1) * k))
        f = np.asarray(store.block(*b)[sl]).reshape(k * k, -1)
        inv = np.asarray(store.inv_norms(*b)[sl]).reshape(k * k)
        acc += store.unit_vectors(f, inv)
        count += 1
    means = acc / count
    pattern = means - means.mean(axis=0, keepdims=True)
    _, sv, vt = np.linalg.svd(pattern, full_matrices=False)
    total = float(((acc / count - (acc / count).mean(0)) ** 2).sum())
    meta = {"tiles": count, "seed": seed, "blocks": len(blocks), "pattern_energy": total}
    return vt.T.astype(np.float32), sv.astype(np.float32), meta
