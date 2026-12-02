"""Which candidates to show: highest score, most uncertain, or most diverse (ONLINE, numpy only).

All modes start from the same spatially NMS-clean, label-free, ranked pool (see
:func:`satfinder.proposals.nms.select`), so every mode returns candidates that are far apart and
never labelled. They only differ in *which* of those candidates they pick:

* ``top``        - best score first (exploit: find more of the object).
* ``uncertain``  - closest to the decision boundary first (active learning: the labels that would
                   change the model most).
* ``diverse``    - greedy k-center on the candidates' mean embeddings (cover all the visually
                   different kinds of "maybe object" instead of ten near-identical ones).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from satfinder.features.store import FeatureStore
from satfinder.proposals.base import Candidate

Selection = Literal["top", "uncertain", "diverse"]


def candidate_vectors(cands: Sequence[Candidate], store: FeatureStore) -> np.ndarray:
    """Unit mean embedding of each candidate's hit patches → ``(n, D)`` float32 (zeros if a
    candidate has no extracted patches)."""
    out = np.zeros((len(cands), store.schema.dim), np.float32)
    if not cands:
        return out
    xy = np.concatenate([np.asarray(c.patches, dtype=np.int64).reshape(-1, 2) for c in cands])
    owner = np.repeat(np.arange(len(cands)), [len(c.patches) for c in cands])
    feats, ok, inv = store.gather(xy[:, 0], xy[:, 1])
    unit = store.unit_vectors(feats, inv)
    np.add.at(out, owner[ok], unit[ok])
    nrm = np.linalg.norm(out, axis=1, keepdims=True)
    return np.divide(out, nrm, out=np.zeros_like(out), where=nrm > 0)


def select_top(cands: Sequence[Candidate], k: int) -> list[Candidate]:
    return list(cands)[:k]


def select_uncertain(cands: Sequence[Candidate], k: int, boundary: float) -> list[Candidate]:
    """Candidates whose mean patch score is nearest to ``boundary`` (ties: higher score first)."""
    return sorted(cands, key=lambda c: (abs(c.mean - boundary), -c.score, c.id))[:k]


def select_diverse(cands: Sequence[Candidate], vecs: np.ndarray, k: int) -> list[Candidate]:
    """Greedy k-center: start with the best-scored candidate, then repeatedly add the one whose
    nearest selected candidate is farthest away (cosine distance on mean embeddings)."""
    n = len(cands)
    if n <= k:
        return list(cands)
    chosen = [0]
    mind = 1.0 - vecs @ vecs[0]
    for _ in range(k - 1):
        mind[chosen] = -np.inf
        nxt = int(np.argmax(mind))  # ties -> lowest index = better ranked
        chosen.append(nxt)
        mind = np.minimum(mind, 1.0 - vecs @ vecs[nxt])
    return [cands[i] for i in chosen]


def mean_pairwise_distance(vecs: np.ndarray) -> float:
    """Mean cosine distance over all pairs (a diversity measure; 0 for fewer than two vectors)."""
    n = len(vecs)
    if n < 2:
        return 0.0
    d = 1.0 - vecs @ vecs.T
    return float(d[np.triu_indices(n, 1)].mean())


def apply_selection(
    pool: Sequence[Candidate],
    mode: Selection,
    k: int,
    *,
    boundary: float,
    store: FeatureStore | None = None,
) -> list[Candidate]:
    """Pick ``k`` of the ranked, NMS-clean ``pool`` according to ``mode``."""
    if mode == "top":
        return select_top(pool, k)
    if mode == "uncertain":
        return select_uncertain(pool, k, boundary)
    if mode == "diverse":
        if store is None:
            raise ValueError("diverse selection needs the feature store")
        return select_diverse(pool, candidate_vectors(pool, store), k)
    raise ValueError(f"unknown selection mode {mode!r}")
