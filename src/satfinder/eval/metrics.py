"""Retrieval metrics (numpy only). Labels are ``1`` positive, ``0`` negative, ``-1`` ignore (don't care).

* ground-truth metrics: :func:`average_precision`, :func:`precision_at_k`, :func:`recall_at_k`,
  :func:`object_recall_at_k`
* agreement with a reference ranking (the raw embeddings): :func:`topk_overlap`, :func:`spearman_top`,
  :func:`ndcg_at_k`, :func:`rbo`
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _rank(scores: np.ndarray) -> np.ndarray:
    """Indices that sort ``scores`` best-first; stable so ties keep their original order."""
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def _valid(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop ignored items (label -1). Returns ``(scores, labels, retrieved)``: a non-finite score
    (``-inf``/NaN, e.g. outside a reranking shortlist) means *not retrieved* — the item is kept, ranks
    below every scored item and can never count as a hit, so missed positives still lower recall/AP."""
    s, y = np.asarray(scores).ravel(), np.asarray(labels).ravel()
    keep = y >= 0
    s, y = s[keep].astype(np.float64), y[keep]
    ok = np.isfinite(s)
    return np.where(ok, s, -np.inf), y, ok


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mean of precision@rank over *all* positives (ignored items dropped first); positives that were
    not retrieved (non-finite score) contribute 0."""
    s, y, ok = _valid(scores, labels)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = _rank(s)
    hit = (y[order] == 1) & ok[order]
    prec = np.cumsum(hit) / np.arange(1, len(y) + 1)
    return float(prec[hit].sum() / n_pos)


def precision_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    s, y, ok = _valid(scores, labels)
    top = _rank(s)[:k]
    return float(((y[top] == 1) & ok[top]).mean()) if len(top) else float("nan")


def recall_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    s, y, ok = _valid(scores, labels)
    n_pos = int((y == 1).sum())
    top = _rank(s)[:k]
    return float(((y[top] == 1) & ok[top]).sum() / n_pos) if n_pos else float("nan")


def object_recall_at_k(scores: np.ndarray, objects: Sequence[np.ndarray], k: int) -> float:
    """Share of ground-truth objects that contain at least one of the top-``k`` scored items.

    ``scores`` is flat; each object is an array of flat indices of the items it covers."""
    s = np.asarray(scores).ravel().astype(np.float64)
    s = np.where(np.isfinite(s), s, -np.inf)
    top = np.zeros(len(s), bool)
    top[_rank(s)[:k]] = True
    return float(np.mean([top[o].any() for o in objects])) if len(objects) else float("nan")


def topk_overlap(scores: np.ndarray, reference: np.ndarray, k: int) -> float:
    """``|top-k(scores) ∩ top-k(reference)| / k`` — recall@k of a compressed ranking vs the raw one."""
    a, b = _rank(scores)[:k], _rank(reference)[:k]
    return len(np.intersect1d(a, b)) / max(len(b), 1)


def spearman_top(scores: np.ndarray, reference: np.ndarray, n: int) -> float:
    """Spearman correlation of the two score vectors restricted to the reference's top-``n`` items."""
    idx = _rank(reference)[:n]
    a, b = np.asarray(scores, np.float64)[idx], np.asarray(reference, np.float64)[idx]
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def ndcg_at_k(scores: np.ndarray, reference: np.ndarray, k: int) -> float:
    """NDCG@k of the ranking by ``scores`` with the reference scores (shifted to be ≥ 0) as gains."""
    ref = np.asarray(reference, np.float64)
    gain = ref - ref.min()
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gain[_rank(scores)[:k]] * disc).sum())
    ideal = float((gain[_rank(reference)[:k]] * disc).sum())
    return dcg / ideal if ideal > 0 else float("nan")


def rbo(a: Sequence[int], b: Sequence[int], p: float = 0.9, depth: int | None = None) -> float:
    """Rank-biased overlap (truncated, Webber et al. 2010), 1.0 for identical lists."""
    depth = depth or min(len(a), len(b))
    seen_a: set[int] = set()
    seen_b: set[int] = set()
    total = 0.0
    for d in range(1, depth + 1):
        seen_a.add(a[d - 1])
        seen_b.add(b[d - 1])
        total += p ** (d - 1) * len(seen_a & seen_b) / d
    norm = sum(p ** (d - 1) for d in range(1, depth + 1))
    return total / norm
