"""Candidate objects and the swappable proposal-engine protocol (ONLINE, numpy only)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class PatchHits:
    """Sparse set of patches that scored above a threshold (global patch coordinates)."""

    px: np.ndarray  # (n,) int64
    py: np.ndarray  # (n,) int64
    score: np.ndarray  # (n,) float32

    def __len__(self) -> int:
        return int(self.px.shape[0])

    @classmethod
    def empty(cls) -> PatchHits:
        return cls(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))

    @classmethod
    def from_dense(cls, scores: np.ndarray, px0: int, py0: int, min_score: float) -> PatchHits:
        """Hits of a dense ``(h, w)`` score map (NaN = invalid) whose top-left patch is (px0, py0)."""
        ys, xs = np.nonzero(scores >= min_score)  # NaN compares False
        return cls(
            xs.astype(np.int64) + px0, ys.astype(np.int64) + py0, scores[ys, xs].astype(np.float32)
        )


@dataclass(frozen=True)
class Candidate:
    """One proposed object. All boxes/centres are in global pixels at the store zoom."""

    id: str  # stable for identical hits: "<px0>_<py0>_<px1>_<py1>"
    px0: int  # tight patch bbox of the hits, x1/y1 exclusive
    py0: int
    px1: int
    py1: int
    box: tuple[float, float, float, float]  # tight box expanded by `expand` patches, in global px
    cx: float  # score-weighted centroid
    cy: float
    lon: float
    lat: float
    area: int  # number of hit patches
    max: float
    mean: float
    score: float  # ranking score (the engine's ``rank_by``)
    patches: tuple[tuple[int, int], ...] = ()  # hit patches (px, py), evenly subsampled to <= 400

    def to_dict(self) -> dict:
        d = asdict(self)
        d["box"] = list(self.box)
        d["patches"] = [list(p) for p in self.patches]
        return d


class ProposalEngine(Protocol):
    """Turns thresholded patch scores into candidate objects. Replaceable without touching the
    retriever or the classifier."""

    def propose(self, hits: PatchHits, *, zoom: int, patch_size: int = 16) -> list[Candidate]: ...
