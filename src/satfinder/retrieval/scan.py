"""Generic block scanner: all patches whose score is >= a threshold (ONLINE, numpy only)."""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import numpy as np

from satfinder.features.store import FeatureStore
from satfinder.proposals.base import PatchHits


class BlockScorer(Protocol):
    """A linear scorer in the store's search space: ``score = finish(û · weights)``, ``û`` the patch's
    search-space unit vector (see :meth:`FeatureStore.unit_dots`)."""

    @property
    def weights(self) -> np.ndarray: ...  # (D,) float32

    def finish(
        self, s: np.ndarray
    ) -> np.ndarray: ...  # cosine-like values -> scores, non-decreasing


PRUNE_PROBE_BLOCKS = 16  # blocks after which a scan drops pruning that does not pay
PRUNE_MAX_LIVE = 0.35  # ... i.e. when more than this share of patches still needs all dimensions


def dot_threshold(scorer: BlockScorer, min_score: float, w: np.ndarray) -> float:
    """A dot value ``t`` with ``finish(s) < min_score`` for every ``s < t`` (``finish`` is
    non-decreasing; bisection over the reachable range ``[-||w||, ||w||]``)."""
    r = float(np.linalg.norm(w)) + 1.0
    lo, hi = -r, r
    f = lambda s: float(scorer.finish(np.array([s], np.float32))[0])  # noqa: E731
    if f(lo) >= min_score:
        return -np.inf
    if f(hi) < min_score:
        return hi
    for _ in range(50):
        mid = (lo + hi) / 2
        if f(mid) >= min_score:
            hi = mid
        else:
            lo = mid
    return lo  # finish(lo) < min_score: patches below lo cannot qualify


SCAN_THREADS = int(os.environ.get("SATFINDER_SCAN_THREADS", "2"))  # numpy releases the GIL
_pool: ThreadPoolExecutor | None = None


def _executor() -> ThreadPoolExecutor | None:
    global _pool
    if SCAN_THREADS <= 1:
        return None
    if _pool is None:
        _pool = ThreadPoolExecutor(SCAN_THREADS, thread_name_prefix="scan")
    return _pool


def scan_store(
    store: FeatureStore, scorer: BlockScorer, min_score: float, max_hits: int = 200_000
) -> tuple[PatchHits, float]:
    """Stream all blocks (bounded memory) and keep patches with ``score >= min_score``.

    If more than ``max_hits`` patches qualify (threshold far too low) only the ``max_hits`` best are
    kept and the threshold actually applied is returned as the second value.

    A store with ``unit_dots_above`` (codec stores) skips patches that provably stay below the
    threshold; the scan stops doing so after ``PRUNE_PROBE_BLOCKS`` blocks if it does not pay.
    Blocks are scored on ``SATFINDER_SCAN_THREADS`` threads (default 2) and collected in block
    order, so the result does not depend on the thread count.
    """
    n = store.n
    w = np.asarray(scorer.weights, np.float32)[:, None]
    above = getattr(store, "unit_dots_above", None)  # exact pruning (codec stores)
    t = dot_threshold(scorer, min_score, w)  # finish(s) < min_score for every s < t
    prune = above is not None and bool(np.isfinite(t))

    def score(b: tuple[int, int], use_above: bool):
        if use_above:
            d, live = above(b[0], b[1], w, t)  # type: ignore[misc]
        else:
            d, live = store.unit_dots(b[0], b[1], w), 1.0
        # finish only where it can reach min_score (same patches as finish(all) >= min_score)
        idx = np.flatnonzero((d[:, 0] >= t) & store.valid_mask(*b).reshape(-1))
        s = scorer.finish(d[idx, 0])
        ok = s >= min_score
        idx = idx[ok]
        return b, idx % n, idx // n, s[ok], live

    blocks = store.block_ids()
    probe, rest = blocks[:PRUNE_PROBE_BLOCKS], blocks[PRUNE_PROBE_BLOCKS:]
    ex = _executor()
    run = (lambda f, bs: ex.map(f, bs)) if ex is not None else map  # noqa: E731
    first = list(run(lambda b: score(b, prune), probe))
    if prune and first and sum(r[4] for r in first) / len(first) > PRUNE_MAX_LIVE:
        prune = False  # most patches need all dimensions anyway: the plain scan is faster

    px_l: list[np.ndarray] = []
    py_l: list[np.ndarray] = []
    sc_l: list[np.ndarray] = []
    total, applied = 0, min_score
    for (bx, by), xs, ys, sc, _ in itertools.chain(first, run(lambda b: score(b, prune), rest)):
        if (
            applied > min_score
        ):  # raised by an earlier prune: as if the block had been scanned at it
            keep = sc >= applied
            xs, ys, sc = xs[keep], ys[keep], sc[keep]
        if ys.size:
            px_l.append(xs.astype(np.int64) + bx * n)
            py_l.append(ys.astype(np.int64) + by * n)
            sc_l.append(sc)
            total += ys.size
        if total > 2 * max_hits:  # prune early so memory stays bounded
            px, py, sc = np.concatenate(px_l), np.concatenate(py_l), np.concatenate(sc_l)
            keep = np.argpartition(sc, -max_hits)[-max_hits:]
            px_l, py_l, sc_l, total = [px[keep]], [py[keep]], [sc[keep]], max_hits
            applied = max(applied, float(sc[keep].min()))
    if not px_l:
        return PatchHits.empty(), applied
    px, py, sc = np.concatenate(px_l), np.concatenate(py_l), np.concatenate(sc_l)
    if sc.size > max_hits:
        keep = np.argpartition(sc, -max_hits)[-max_hits:]
        px, py, sc = px[keep], py[keep], sc[keep]
        applied = max(applied, float(sc.min()))
    ok = sc >= applied
    return PatchHits(px[ok], py[ok], sc[ok].astype(np.float32)), applied
