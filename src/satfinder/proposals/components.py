"""Connected-components proposal engine on a *sparse* set of hit patches.

Working on sparse hits (not a dense map) means components naturally cross block and tile borders
and the cost scales with the number of hits, not with the size of the city.

Known limitations (by design; see tests): touching objects merge into one candidate, and an object
with a gap of ≥ 1 patch between its parts splits into several. The engine is behind the
:class:`~satfinder.proposals.base.ProposalEngine` protocol so it can be replaced.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Literal

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from satfinder.imagery.geo import global_px_to_lonlat
from satfinder.proposals.base import Candidate, PatchHits

MAX_CANDIDATE_PATCHES = 400  # patches kept per candidate (even subsample of the hits)
_KEY = 1 << 24  # y * _KEY + x  (global patch coordinates stay far below 2**24 at zoom <= 21)
_NEIGHBOURS = {4: [(1, 0), (0, 1)], 8: [(1, 0), (0, 1), (1, 1), (-1, 1)]}  # forward half only


def connected_labels(px: np.ndarray, py: np.ndarray, connectivity: Literal[4, 8] = 8) -> np.ndarray:
    """Component label (0..k-1) of each hit patch; patches are connected if they are neighbours."""
    n = px.shape[0]
    if n == 0:
        return np.zeros(0, np.int64)
    keys = py.astype(np.int64) * _KEY + px.astype(np.int64)
    order = np.argsort(keys)
    sorted_keys = keys[order]
    src: list[np.ndarray] = []
    dst: list[np.ndarray] = []
    for dx, dy in _NEIGHBOURS[connectivity]:
        nb = sorted_keys + dy * _KEY + dx
        pos = np.searchsorted(sorted_keys, nb)
        pos[pos == n] = n - 1
        hit = sorted_keys[pos] == nb
        src.append(order[np.nonzero(hit)[0]])
        dst.append(order[pos[hit]])
    s, d = np.concatenate(src), np.concatenate(dst)
    graph = coo_matrix((np.ones(s.shape[0], np.int8), (s, d)), shape=(n, n))
    return connected_components(graph, directed=False)[1].astype(np.int64)


class ConnectedComponentsEngine:
    """Group hit patches into components, one :class:`Candidate` per component.

    Args:
        connectivity: 4 or 8 neighbour connectivity.
        min_area: drop components with fewer hit patches.
        max_area: drop components larger than this (e.g. a threshold so low that a whole district
            lights up); ``None`` keeps everything.
        expand: padding (in patches) added around the tight bbox for the reported ``box``.
        rank_by: ``max`` | ``mean`` | ``sum`` of the component's patch scores -> ``Candidate.score``.
    """

    def __init__(
        self,
        connectivity: Literal[4, 8] = 8,
        min_area: int = 1,
        max_area: int | None = None,
        expand: int = 1,
        rank_by: Literal["max", "mean", "sum"] = "max",
    ) -> None:
        self.connectivity, self.min_area, self.max_area = connectivity, min_area, max_area
        self.expand, self.rank_by = expand, rank_by

    def _components(self, hits: PatchHits, patch_size: int) -> dict[str, np.ndarray]:
        """Per-component arrays (after the area filter), ranked best first by ``(-score, id)``.
        ``order``/``starts``/``area`` index the hits sorted by component (for the patch lists)."""
        labels = connected_labels(hits.px, hits.py, self.connectivity)
        order = np.argsort(labels, kind="stable")
        lab = labels[order]
        starts = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]])
        px, py, sc = hits.px[order], hits.py[order], hits.score[order].astype(np.float64)
        area = np.diff(np.r_[starts, lab.shape[0]])
        x0, x1 = np.minimum.reduceat(px, starts), np.maximum.reduceat(px, starts) + 1
        y0, y1 = np.minimum.reduceat(py, starts), np.maximum.reduceat(py, starts) + 1
        smax = np.maximum.reduceat(sc, starts)
        ssum = np.add.reduceat(sc, starts)
        wx = np.add.reduceat(sc * (px + 0.5), starts) / ssum  # score-weighted centroid in patches
        wy = np.add.reduceat(sc * (py + 0.5), starts) / ssum
        mean = ssum / area
        keep = area >= self.min_area
        if self.max_area is not None:
            keep &= area <= self.max_area
        score = {"max": smax, "mean": mean, "sum": ssum}[self.rank_by]
        ids = np.char.add(
            np.char.add(np.char.add(x0.astype(str), "_"), np.char.add(y0.astype(str), "_")),
            np.char.add(np.char.add(x1.astype(str), "_"), y1.astype(str)),
        )
        idx = np.flatnonzero(keep)
        idx = idx[np.lexsort((ids[idx], -score[idx]))]  # best first; ties by id (as ``rank``)
        return {
            "idx": idx, "px": px, "py": py, "starts": starts, "area": area, "x0": x0, "y0": y0,
            "x1": x1, "y1": y1, "smax": smax, "mean": mean, "score": score, "wx": wx, "wy": wy,
            "ids": ids,
        }  # fmt: skip

    def _candidate(self, c: dict[str, np.ndarray], i: int, zoom: int, patch_size: int) -> Candidate:
        a = int(c["area"][i])
        cx, cy = float(c["wx"][i] * patch_size), float(c["wy"][i] * patch_size)
        lon, lat = global_px_to_lonlat(cx, cy, zoom)
        lo = int(c["starts"][i])
        step = max(1, -(-a // MAX_CANDIDATE_PATCHES))
        px, py = c["px"][lo : lo + a : step], c["py"][lo : lo + a : step]
        x0, y0, x1, y1, e = c["x0"][i], c["y0"][i], c["x1"][i], c["y1"][i], self.expand
        return Candidate(
            id=str(c["ids"][i]),
            px0=int(x0),
            py0=int(y0),
            px1=int(x1),
            py1=int(y1),
            box=(
                float((x0 - e) * patch_size),
                float((y0 - e) * patch_size),
                float((x1 + e) * patch_size),
                float((y1 + e) * patch_size),
            ),
            cx=cx,
            cy=cy,
            lon=lon,
            lat=lat,
            area=a,
            max=float(c["smax"][i]),
            mean=float(c["mean"][i]),
            score=float(c["score"][i]),
            patches=tuple(zip(px.tolist(), py.tolist(), strict=True)),
        )

    def propose(self, hits: PatchHits, *, zoom: int, patch_size: int = 16) -> list[Candidate]:
        """Every component as a :class:`Candidate`, best first."""
        if len(hits) == 0:
            return []
        c = self._components(hits, patch_size)
        return [self._candidate(c, int(i), zoom, patch_size) for i in c["idx"]]

    def ranked(
        self,
        hits: PatchHits,
        *,
        zoom: int,
        patch_size: int = 16,
        exclude: Sequence[tuple[float, float, float, float]] = (),
    ) -> tuple[int, Iterator[Candidate]]:
        """``(number of candidates, iterator best first)`` without building every candidate: the
        ones whose tight hit box overlaps a box in ``exclude`` are dropped up front (vectorised, as
        :func:`~satfinder.proposals.nms.exclude_labeled`) and the rest are built only as the caller
        consumes them (NMS stops after ``k``). The count is taken before the exclusion."""
        if len(hits) == 0:
            return 0, iter(())
        c = self._components(hits, patch_size)
        idx = c["idx"]
        n = int(idx.size)
        if len(exclude) and n:
            b = np.asarray(exclude, np.float64)  # (m, 4)
            tx0, ty0 = c["x0"][idx] * 16.0, c["y0"][idx] * 16.0
            tx1, ty1 = c["x1"][idx] * 16.0, c["y1"][idx] * 16.0
            hit = (
                (tx0[:, None] < b[None, :, 2])
                & (b[None, :, 0] < tx1[:, None])
                & (ty0[:, None] < b[None, :, 3])
                & (b[None, :, 1] < ty1[:, None])
            ).any(axis=1)
            idx = idx[~hit]
        return n, (self._candidate(c, int(i), zoom, patch_size) for i in idx)
