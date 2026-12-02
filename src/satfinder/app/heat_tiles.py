"""Cached heatmap tiles (ONLINE): a query is registered once, then the viewer fetches immutable tiles.

Panning the map used to recompute one PNG for the whole view; now the heatmap is a tile pyramid on the
block grid, so the browser and the viewer's tile cache reuse everything already seen and only new
tiles are computed (idea from DinoSats, github.com/calebrob6/dinosats: per-block scoring + caching).

* **Query:** labels + retriever settings -> a scorer (``weights``/``finish``, see
  :class:`~satfinder.retrieval.scan.BlockScorer`) and a *fixed* colour range for the whole map (v1
  scaled over its whole image; here min-max of a strided random sample of the store, so the colours do
  not change while panning). Its id is a hash of everything that determines the tiles, so the same
  labels map to the same URLs (browser cache hits across reloads).
* **Tile ``(k, tx, ty)``:** ``n × n`` pixels (``n`` = patches per block edge) covering blocks
  ``[tx·2^k, (tx+1)·2^k) × [ty·2^k, …)``. ``k = 0``: one pixel per patch, scored with the fast block
  path (:meth:`FeatureStore.unit_dots`); ``k > 0``: 2×2 max-pooling of the four ``k − 1`` children
  (a small object stays visible when zoomed out). Scores are cached (LRU), PNGs are rendered with the
  v1 colours (:mod:`satfinder.app.colormap`).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from satfinder.app.colormap import v1_colormap
from satfinder.features.store import FeatureStore
from satfinder.retrieval.scan import BlockScorer

MAX_K = 6  # coarsest level: 64 x 64 blocks per tile
SAMPLE_PATCHES = 8192  # for the colour range of cosine scores


@dataclass
class HeatQuery:
    id: str
    store: FeatureStore
    scorer: BlockScorer  # weights (D,) and finish(scores) -> scores
    probability: bool  # classifier probabilities in [0, 1] (else cosine, min-max scaled)
    lo: float
    hi: float

    def to_unit(self, s: np.ndarray) -> np.ndarray:
        if self.probability:
            return np.clip(s, 0.0, 1.0)
        return np.clip((s - self.lo) / max(self.hi - self.lo, 1e-6), 0.0, 1.0)


@dataclass
class HeatTiles:
    """Registered queries and the score tiles computed for them (both LRU, thread-safe)."""

    max_queries: int = 64
    max_k: int = MAX_K  # coarsest level served (the Space caps it: a level-k tile scans 4^k blocks)
    max_tiles: int = 2048  # n x n float32 each (64 kB at n = 128): <= 128 MB
    _queries: OrderedDict = field(default_factory=OrderedDict)
    _tiles: OrderedDict = field(default_factory=OrderedDict)
    _samples: dict = field(default_factory=dict)
    _coarse: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # --- queries -------------------------------------------------------------------------------
    def sample_units(self, store: FeatureStore) -> np.ndarray:
        """Search-space unit vectors of a fixed random sample of the store (cached per store)."""
        key = id(store)
        if key not in self._samples:
            px, py = store.sample_patches(SAMPLE_PATCHES, np.random.default_rng(0))
            feats, ok, inv = store.gather(px, py)
            self._samples[key] = store.unit_vectors(feats[ok], inv[ok])
        return self._samples[key]

    def register(
        self, store: FeatureStore, scorer: BlockScorer, probability: bool, identity: object
    ) -> HeatQuery:
        """Register (or look up) the query; ``identity`` is everything that determines its scores."""
        qid = hashlib.sha1(
            # len(store): a block subset (the default store) shares the full store's schema id
            json.dumps(
                [store.schema.schema_id, len(store), identity], sort_keys=True, default=str
            ).encode()
        ).hexdigest()[:20]
        with self._lock:
            if qid in self._queries:
                self._queries.move_to_end(qid)
                return self._queries[qid]
        if probability:
            lo, hi = 0.0, 1.0
        else:
            s = self.sample_units(store) @ np.asarray(scorer.weights, np.float32).reshape(-1)
            s = scorer.finish(s)
            lo, hi = float(s.min()), float(s.max())
        q = HeatQuery(qid, store, scorer, probability, lo, hi)
        with self._lock:
            self._queries[qid] = q
            while len(self._queries) > self.max_queries:
                old, _ = self._queries.popitem(last=False)
                for key in [t for t in self._tiles if t[0] == old]:
                    del self._tiles[key]
        return q

    def get(self, qid: str) -> HeatQuery | None:
        with self._lock:
            q = self._queries.get(qid)
            if q is not None:
                self._queries.move_to_end(qid)
            return q

    # --- tiles ---------------------------------------------------------------------------------
    def has_data(self, store: FeatureStore, k: int, tx: int, ty: int) -> bool:
        """Does tile ``(k, tx, ty)`` overlap any stored block?"""
        key = (id(store), k)
        if key not in self._coarse:
            self._coarse[key] = {(bx >> k, by >> k) for bx, by in store.block_ids()}
        return (tx, ty) in self._coarse[key]

    def scores(self, q: HeatQuery, k: int, tx: int, ty: int) -> np.ndarray:
        """``(n, n)`` float32 scores of a tile (NaN where nothing is stored), cached."""
        key = (q.id, k, tx, ty)
        with self._lock:
            if key in self._tiles:
                self._tiles.move_to_end(key)
                return self._tiles[key]
        n = q.store.n
        if not self.has_data(q.store, k, tx, ty):
            out = np.full((n, n), np.nan, np.float32)
        elif k == 0:
            w = np.asarray(q.scorer.weights, np.float32).reshape(-1, 1)
            s = q.scorer.finish(q.store.unit_dots(tx, ty, w)[:, 0]).reshape(n, n)
            out = np.where(q.store.valid_mask(tx, ty), s, np.nan).astype(np.float32)
        else:
            big = np.empty((2 * n, 2 * n), np.float32)
            for j in (0, 1):
                for i in (0, 1):
                    big[j * n : (j + 1) * n, i * n : (i + 1) * n] = self.scores(
                        q, k - 1, 2 * tx + i, 2 * ty + j
                    )
            quads = big.reshape(n, 2, n, 2)
            with np.errstate(invalid="ignore"):  # all-NaN 2x2 cells stay NaN
                out = np.fmax(
                    np.fmax(quads[:, 0, :, 0], quads[:, 0, :, 1]),
                    np.fmax(quads[:, 1, :, 0], quads[:, 1, :, 1]),
                )
        with self._lock:
            self._tiles[key] = out
            while len(self._tiles) > self.max_tiles:
                self._tiles.popitem(last=False)
        return out

    def rgba(self, q: HeatQuery, k: int, tx: int, ty: int) -> np.ndarray:
        """The tile in v1 colours, transparent where nothing is stored."""
        s = self.scores(q, k, tx, ty)
        ok = np.isfinite(s)
        rgba = v1_colormap(q.to_unit(np.nan_to_num(s, nan=0.0)).astype(np.float32))
        rgba[..., 3] = np.where(ok, 255, 0).astype(np.uint8)
        return rgba
