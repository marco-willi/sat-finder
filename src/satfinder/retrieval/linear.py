"""Logistic-regression retriever trained from user feedback (ONLINE: numpy + scipy, no sklearn).

Training data (all L2-normalised patch embeddings, i.e. cosine geometry):

* **positives** - the patches of every positive annotation (its hit patches, or the patches under
  its box), every annotation weighted equally no matter how large it is;
* **explicit negatives** - the same for negative annotations, given a large share of the negative
  weight (they are rare and informative);
* **background** - random patches from the whole store as *implicit* negatives. Almost everything is
  not the object being searched for, so this teaches the classifier what "ordinary" looks like
  (positive-unlabelled learning). If the object is very common some background patches are secretly
  positive; the class balance below limits the damage.

The score of a patch is ``sigmoid(w . x_unit + b)``, so scanning a block is one dot product per patch
(same cost as the prototype), and the decision boundary is at probability 0.5.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from satfinder.annotations.models import Annotation
from satfinder.features.aggregate import box_patch_weights
from satfinder.features.store import FeatureStore
from satfinder.retrieval.prototypes import cosine_scores
from satfinder.retrieval.scan import scan_store

MAX_PATCHES_PER_ANNOTATION = 256


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # overflow-free


@dataclass
class TrainingSet:
    """Unit-normalised features plus per-sample weights."""

    x: np.ndarray  # (n, D) float32
    y: np.ndarray  # (n,) 0/1
    weight: np.ndarray  # (n,) float64
    n_pos: int = 0
    n_neg: int = 0
    n_bg: int = 0
    n_pos_ann: int = 0
    n_neg_ann: int = 0
    background_mean: np.ndarray | None = field(default=None, repr=False)


def annotation_features(
    a: Annotation, store: FeatureStore, max_patches: int = MAX_PATCHES_PER_ANNOTATION
) -> np.ndarray:
    """Unit-normalised features of the patches an annotation refers to (≤ ``max_patches``, evenly
    subsampled); empty array if none of them was extracted."""
    if a.patches:
        xy = np.asarray(a.patches, dtype=np.int64)
    else:
        px0, py0, w = box_patch_weights(a.box, store.schema.patch_size)
        ys, xs = np.nonzero(w > 0)
        xy = np.stack([xs + px0, ys + py0], axis=1).astype(np.int64)
    if len(xy) > max_patches:
        xy = xy[:: -(-len(xy) // max_patches)]
    feats, ok, inv = store.gather(xy[:, 0], xy[:, 1])
    return store.unit_vectors(feats[ok], inv[ok])


def build_training_set(
    annotations: Sequence[Annotation],
    store: FeatureStore,
    *,
    n_background: int = 4000,
    explicit_neg_share: float = 0.5,
    seed: int = 0,
) -> TrainingSet:
    """Assemble weighted training data from annotations (uncertain labels are ignored).

    Class-balanced weights: the positives and the negatives each carry total weight 1. Among the
    negatives, the explicit (user-labelled) ones take ``explicit_neg_share`` and the random background
    the rest (all of it if there are no explicit negatives, and vice versa). Within a group every
    annotation counts equally however many patches it covers, so one labelled bridge is not drowned
    by thousands of background patches.
    """
    rng = np.random.default_rng(seed)
    pos_groups = [
        f for a in annotations if a.label == "pos" and len(f := annotation_features(a, store))
    ]
    neg_groups = [
        f for a in annotations if a.label == "neg" and len(f := annotation_features(a, store))
    ]
    if not pos_groups:
        raise LookupError("no positive example has extracted features")
    bx, by = (
        store.sample_patches(n_background, rng) if n_background else (np.zeros(0, np.int64),) * 2
    )
    feats, ok, inv = store.gather(bx, by)
    bg = store.unit_vectors(feats[ok], inv[ok])

    if neg_groups and len(bg):
        w_exp, w_bg = explicit_neg_share, 1.0 - explicit_neg_share
    else:
        w_exp, w_bg = (1.0 if neg_groups else 0.0), (1.0 if len(bg) else 0.0)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    for groups, label, total in ((pos_groups, 1, 1.0), (neg_groups, 0, w_exp)):
        for g in groups:
            xs.append(g)
            ys.append(np.full(len(g), label))
            ws.append(
                np.full(len(g), total / len(groups) / len(g))
            )  # every annotation counts equally
    if len(bg):
        xs.append(bg)
        ys.append(np.zeros(len(bg), int))
        ws.append(np.full(len(bg), w_bg / len(bg)))
    x = np.concatenate(xs)
    return TrainingSet(
        x=x,
        y=np.concatenate(ys),
        weight=np.concatenate(ws),
        n_pos=int(sum(len(g) for g in pos_groups)),
        n_neg=int(sum(len(g) for g in neg_groups)),
        n_bg=len(bg),
        n_pos_ann=len(pos_groups),
        n_neg_ann=len(neg_groups),
        background_mean=bg.mean(axis=0) if len(bg) else x.mean(axis=0),
    )


def fit_logistic(
    x: np.ndarray, y: np.ndarray, weight: np.ndarray, lam: float, max_iter: int = 300
) -> tuple[np.ndarray, float, bool]:
    """Weighted L2 logistic regression: minimise ``(1/S) sum_i s_i logloss_i + (lam/2) ||w||^2``
    with ``S = sum s_i`` (so ``lam`` is independent of the data size). Returns ``(w, b, converged)``.

    Solved by Newton-CG with the exact Hessian-vector product ``X^T diag(s p (1-p)) X v + lam v``:
    the objective is smooth and strictly convex, so it converges in ~8 iterations (~15 ms for
    ~4.5k samples x 256 dims on 2 cores; L-BFGS-B needed ~30 iterations and ~0.45 s, mostly
    solver overhead, and stopped at a less precise optimum)."""
    n, d = x.shape
    s = weight / weight.sum()
    y = y.astype(np.float64)
    x64 = x.astype(np.float64)

    def fun(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:d], theta[d]
        z = x64 @ w + b
        # logloss = log(1 + e^z) - y z   (stable)
        loss = float(np.sum(s * (np.logaddexp(0.0, z) - y * z)) + 0.5 * lam * (w @ w))
        r = s * (sigmoid(z) - y)
        return loss, np.concatenate([x64.T @ r + lam * w, [r.sum()]])

    def hessp(theta: np.ndarray, v: np.ndarray) -> np.ndarray:
        p = sigmoid(x64 @ theta[:d] + theta[d])
        hv = s * p * (1.0 - p) * (x64 @ v[:d] + v[d])
        return np.concatenate([x64.T @ hv + lam * v[:d], [hv.sum()]])

    res = minimize(
        fun, np.zeros(d + 1), jac=True, hessp=hessp, method="Newton-CG",
        options={"maxiter": max_iter},
    )  # fmt: skip
    return res.x[:d].astype(np.float32), float(res.x[d]), bool(res.success)


class LogisticRetriever:
    """``score = sigmoid(w . x_unit + b)``; trained with :meth:`fit`."""

    def __init__(self, lam: float = 1e-4, max_iter: int = 300) -> None:
        self.lam, self.max_iter = lam, max_iter
        self.w: np.ndarray | None = None
        self.b = 0.0
        self.info: dict = {}

    def fit(self, ts: TrainingSet) -> LogisticRetriever:
        t0 = time.perf_counter()
        mu = ts.background_mean if ts.background_mean is not None else ts.x.mean(axis=0)
        w, b, ok = fit_logistic(ts.x - mu, ts.y, ts.weight, self.lam, self.max_iter)
        self.w, self.b = (
            w,
            b - float(w @ mu),
        )  # fold the centring into the bias: logit = w.x_unit + b
        self.info = {
            "n_pos": ts.n_pos,
            "n_neg": ts.n_neg,
            "n_bg": ts.n_bg,
            "n_pos_ann": ts.n_pos_ann,
            "n_neg_ann": ts.n_neg_ann,
            "converged": ok,
            "train_ms": (time.perf_counter() - t0) * 1000,
        }
        return self

    # --- scoring ----------------------------------------------------------------------------------
    def score_vectors(self, x: np.ndarray) -> np.ndarray:
        """``(..., D)`` embeddings (any scale) → probabilities ``(...)``."""
        assert self.w is not None, "call fit() first"
        x = x.astype(np.float32)
        z = (x @ self.w) / (np.linalg.norm(x, axis=-1) + 1e-8) + self.b
        return sigmoid(z).astype(np.float32)

    @property
    def weights(self) -> np.ndarray:
        assert self.w is not None, "call fit() first"
        return self.w

    def finish(self, s: np.ndarray) -> np.ndarray:
        """``s = û · w`` (search-space unit vectors) -> probability."""
        return sigmoid(s + self.b).astype(np.float32)

    def score_block(self, block: np.ndarray, inv_norm: np.ndarray) -> np.ndarray:
        """Uncentred probabilities of a raw block (callers outside a store; the scan uses
        :meth:`FeatureStore.unit_dots`)."""
        assert self.w is not None, "call fit() first"
        return sigmoid(cosine_scores(block, self.w, inv_norm) + self.b).astype(np.float32)

    def score_window(
        self, store: FeatureStore, px0: int, py0: int, px1: int, py1: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Probability map of patches ``[px0, px1) x [py0, py1)`` → ``(scores, valid)`` (NaN where invalid)."""
        d, ok = store.window_unit_dots(px0, py0, px1, py1, self.weights)
        sc = self.finish(d[..., 0])
        sc[~ok] = np.nan
        return sc, ok

    def scan(self, store: FeatureStore, min_prob: float, max_hits: int = 200_000):
        return scan_store(store, self, min_prob, max_hits)
