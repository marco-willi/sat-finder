"""Prototype (cosine) retrieval, v1's baseline, computed chunk-wise over blocks.

v1 formula: ``q = normalize(mean(pos)) − w · normalize(mean(neg))`` (w = 0.5), renormalised; score
= cosine(patch, q). v1 min–max normalised each map, which makes scores incomparable between
queries, so here ``score`` is the raw cosine and any display scaling is done by the caller.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from satfinder.features.store import FeatureStore
from satfinder.proposals.base import PatchHits
from satfinder.retrieval.scan import scan_store

EPS = 1e-8


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + EPS)


def build_query(
    pos: Sequence[np.ndarray], neg: Sequence[np.ndarray] = (), neg_weight: float = 0.5
) -> np.ndarray:
    """Unit query vector from positive and negative example embeddings."""
    if len(pos) == 0:
        raise ValueError("need at least one positive example")
    q = _unit(np.mean(np.asarray(pos, dtype=np.float32), axis=0))
    if len(neg):
        q = _unit(q - neg_weight * _unit(np.mean(np.asarray(neg, dtype=np.float32), axis=0)))
    return q.astype(np.float32)


def cosine_scores(
    x: np.ndarray, q: np.ndarray, inv_norm: np.ndarray | None = None, chunk: int = 2048
) -> np.ndarray:
    """Cosine of every row of ``x`` ``(..., D)`` with unit vector ``q`` -> ``(...)`` float32.

    Works on fp16 input in small chunks (2048 rows ~ 8 MB in fp32 fits the CPU cache; 65536-row
    chunks were 10x slower on 2 cores). Pass precomputed ``inv_norm`` ``(...)`` to skip the norms.
    """
    flat = x.reshape(-1, x.shape[-1])
    inv = None if inv_norm is None else np.asarray(inv_norm, dtype=np.float32).reshape(-1)
    out = np.empty(flat.shape[0], dtype=np.float32)
    for i in range(0, flat.shape[0], chunk):
        c = flat[i : i + chunk].astype(np.float32)
        dots = c @ q
        out[i : i + chunk] = (
            dots * inv[i : i + chunk]
            if inv is not None
            else dots / (np.linalg.norm(c, axis=1) + EPS)
        )
    return out.reshape(x.shape[:-1])


class CosineScorer:
    """Block scorer: cosine similarity (in the store's search space) to a unit query vector."""

    def __init__(self, q: np.ndarray) -> None:
        self.q = q

    @property
    def weights(self) -> np.ndarray:
        return self.q

    def finish(self, s: np.ndarray) -> np.ndarray:
        return s

    def score_block(self, block: np.ndarray, inv_norm: np.ndarray) -> np.ndarray:
        """Uncentred cosine of a raw block (kept for callers outside a store; the scan uses
        :meth:`FeatureStore.unit_dots`)."""
        return cosine_scores(block, self.q, inv_norm)


@dataclass(frozen=True)
class Hit:
    px: int  # global patch index
    py: int
    score: float


class PrototypeRetriever:
    """Prototype search on a :class:`FeatureStore` (never loads the whole store)."""

    def __init__(self, store: FeatureStore, neg_weight: float = 0.5) -> None:
        self.store = store
        self.neg_weight = neg_weight

    def feature_at(self, px: int, py: int) -> np.ndarray | None:
        """Search-space unit vector of one global patch (float32) or None if not extracted."""
        arr, ok = self.store.read_patches(px, py, px + 1, py + 1)
        if not ok[0, 0]:
            return None
        inv = self.store.read_inv_norms(px, py, px + 1, py + 1)
        return self.store.unit_vectors(arr[0, 0], inv[0, 0])

    def query(
        self, pos: Sequence[tuple[int, int]], neg: Sequence[tuple[int, int]] = ()
    ) -> np.ndarray:
        """Query from global patch coordinates; unextracted patches are an error."""

        def vecs(pts: Sequence[tuple[int, int]]) -> list[np.ndarray]:
            out = []
            for px, py in pts:
                v = self.feature_at(px, py)
                if v is None:
                    raise LookupError(f"no features at patch ({px}, {py})")
                out.append(v)
            return out

        return build_query(vecs(pos), vecs(neg), self.neg_weight)

    def score_window(
        self, q: np.ndarray, px0: int, py0: int, px1: int, py1: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Raw cosine map for patches ``[px0, px1) × [py0, py1)`` → ``(scores, valid)``."""
        d, ok = self.store.window_unit_dots(px0, py0, px1, py1, np.asarray(q, np.float32))
        s = d[..., 0]
        s[~ok] = np.nan
        return s, ok

    def scan(
        self, q: np.ndarray, min_score: float, max_hits: int = 200_000
    ) -> tuple[PatchHits, float]:
        """All patches with cosine >= ``min_score`` (see :func:`~satfinder.retrieval.scan.scan_store`)."""
        return scan_store(self.store, CosineScorer(q), min_score, max_hits)

    def search_all(self, q: np.ndarray, k: int = 100) -> list[Hit]:
        """Top-``k`` patches over all blocks, streaming block by block (bounded memory)."""
        n = self.store.n
        heap: list[tuple[float, int, int]] = []  # min-heap of (score, px, py)
        w = np.asarray(q, np.float32)[:, None]
        for bx, by in self.store.block_ids():
            s = self.store.unit_dots(bx, by, w)[:, 0].reshape(n, n)
            s = np.where(self.store.valid_mask(bx, by), s, -np.inf)
            flat = s.ravel()
            top = np.argpartition(flat, -min(k, flat.size))[-min(k, flat.size) :]
            for idx in top:
                if np.isfinite(flat[idx]):
                    heapq.heappush(
                        heap, (float(flat[idx]), bx * n + int(idx % n), by * n + int(idx // n))
                    )
                    if len(heap) > k:
                        heapq.heappop(heap)
        return [Hit(px, py, sc) for sc, px, py in sorted(heap, reverse=True)]
