"""Benchmark harness: ground truth + the same patches seen through different representations (OFFLINE).

Holds, per representation ("variant": the raw fp16 store or any compressed store), the features of every
valid patch of the **test area** in memory together with its inverse norm, so that scoring a query is one
matrix product. Queries are built from objects of the **train area**, scored on the test area.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from satfinder.annotations.models import Annotation
from satfinder.eval.datasets import EvalSet
from satfinder.features.store import FeatureStore
from satfinder.retrieval.linear import LogisticRetriever, TrainingSet
from satfinder.retrieval.prototypes import build_query


@dataclass
class TestArea:
    """Valid test-area patches (in the raw store) with their labels, in one flat order."""

    xy: np.ndarray  # (M, 2) global patch coordinates (px, py)
    flat: np.ndarray  # (M,) index into the eval grid (y * w + x)
    labels: dict[str, np.ndarray]  # category -> (M,) int8 (1 / 0 / -1)
    objects: dict[str, list[np.ndarray]]  # category -> test objects as arrays of indices into M


@dataclass
class Harness:
    es: EvalSet
    raw: FeatureStore
    variants: dict[str, FeatureStore]
    # blocks the classifier's random background negatives come from — identical for every variant and
    # never overlapping the test area (None: the variant's whole store, which differs between stores)
    bg_blocks: list[tuple[int, int]] | None = None
    area: TestArea = field(init=False)
    _feats: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        g = self.es.grid
        ys, xs = np.nonzero(self.es.test)
        xy = np.stack([xs + g.px0, ys + g.py0], axis=1).astype(np.int64)
        _, ok, _ = self.raw.gather(xy[:, 0], xy[:, 1])
        xy, ys, xs = xy[ok], ys[ok], xs[ok]
        flat = ys * g.w + xs
        pos_in_m = np.full(g.w * g.h, -1, np.int64)
        pos_in_m[flat] = np.arange(len(flat))
        labels = {c: self.es.labels[c][ys, xs] for c in self.es.categories}
        objects = {}
        for c in self.es.categories:
            objs = [pos_in_m[o] for o in self.es.split_objects(c, "test")]
            objects[c] = [o[o >= 0] for o in objs if (o >= 0).any()]
        self.area = TestArea(xy, flat, labels, objects)

    # --- features ------------------------------------------------------------------------------------
    def test_features(self, variant: str) -> tuple[np.ndarray, np.ndarray]:
        """``(X (M, D') float32, inv_norm (M,))`` of the test-area patches in ``variant``'s space (cached)."""
        if variant not in self._feats:
            store = self.variants[variant]
            xs, invs = [], []
            for i in range(0, len(self.area.xy), 32768):
                c = self.area.xy[i : i + 32768]
                f, _, inv = store.gather(c[:, 0], c[:, 1])
                dt = np.float32 if store.schema.dim <= 256 else np.float16
                if store.center is not None:  # centred search space: keep û itself, norm 1
                    xs.append(store.unit_vectors(f, inv).astype(dt))
                    invs.append((inv > 0).astype(np.float32))
                else:
                    xs.append(f.astype(dt))
                    invs.append(inv)
            self._feats[variant] = (np.concatenate(xs), np.concatenate(invs))
        return self._feats[variant]

    def drop(self, variant: str) -> None:
        self._feats.pop(variant, None)

    def objects_features(self, variant: str, patch_xy: list[np.ndarray]) -> list[np.ndarray]:
        """Unit-normalised features of each object's patches (``patch_xy[i]`` is ``(k, 2)`` global coords)."""
        store, out = self.variants[variant], []
        for xy in patch_xy:
            f, ok, inv = store.gather(xy[:, 0], xy[:, 1])
            out.append(store.unit_vectors(f[ok], inv[ok]))
        return out

    # --- scoring -------------------------------------------------------------------------------------
    def score(self, variant: str, w: np.ndarray, bias: float = 0.0) -> np.ndarray:
        """``(X · w) * inv_norm + bias`` for all test patches (the cosine / logit of a linear scorer)."""
        x, inv = self.test_features(variant)
        out = np.empty(len(x), np.float32)
        wf = w.astype(np.float32)
        for i in range(0, len(x), 16384):
            out[i : i + 16384] = x[i : i + 16384].astype(np.float32) @ wf
        return out * inv + bias

    def prototype_scores(
        self, variant: str, pos: list[np.ndarray], neg: list[np.ndarray], neg_weight: float = 0.5
    ) -> np.ndarray:
        q = build_query([p.mean(0) for p in pos], [n.mean(0) for n in neg], neg_weight)
        return self.score(variant, q)

    def classifier_scores(
        self, variant: str, pos: list[np.ndarray], neg: list[np.ndarray], store_bg: int = 4000, **kw
    ) -> tuple[np.ndarray, LogisticRetriever]:
        """Train the Phase-2 classifier on example groups (unit features) + random background patches."""
        ts = training_set(self.variants[variant], pos, neg, store_bg, blocks=self.bg_blocks, **kw)
        lr = LogisticRetriever(lam=kw.get("lam", 1e-4)).fit(ts)
        return self.score(variant, lr.w, lr.b), lr


def training_set(
    store: FeatureStore,
    pos: list[np.ndarray],
    neg: list[np.ndarray],
    n_bg: int = 4000,
    *,
    seed: int = 0,
    explicit_neg_share: float = 0.5,
    blocks: list[tuple[int, int]] | None = None,
    **_,
) -> TrainingSet:
    """Same weighting as :func:`satfinder.retrieval.linear.build_training_set`, from ready feature groups."""
    rng = np.random.default_rng(seed)
    bx, by = store.sample_patches(n_bg, rng, blocks)
    f, ok, inv = store.gather(bx, by)
    bg = store.unit_vectors(f[ok], inv[ok])
    w_exp, w_bg = (explicit_neg_share, 1 - explicit_neg_share) if neg else (0.0, 1.0)
    xs, ys, ws = [], [], []
    for groups, label, total in ((pos, 1, 1.0), (neg, 0, w_exp)):
        for g in groups:
            xs.append(g)
            ys.append(np.full(len(g), label))
            ws.append(np.full(len(g), total / len(groups) / len(g)))
    xs.append(bg)
    ys.append(np.zeros(len(bg), int))
    ws.append(np.full(len(bg), w_bg / len(bg)))
    x = np.concatenate(xs)
    return TrainingSet(
        x=x,
        y=np.concatenate(ys),
        weight=np.concatenate(ws),
        n_pos=sum(len(g) for g in pos),
        n_neg=sum(len(g) for g in neg),
        n_bg=len(bg),
        n_pos_ann=len(pos),
        n_neg_ann=len(neg),
        background_mean=bg.mean(0),
    )


def annotations_from_objects(objs: list[np.ndarray], grid, label: str = "pos") -> list[Annotation]:
    """Annotations (hit patches) for eval-grid objects (flat indices)."""
    anns = []
    for o in objs:
        ys, xs = np.divmod(o, grid.w)
        patches = [(int(x + grid.px0), int(y + grid.py0)) for x, y in zip(xs, ys, strict=True)]
        anns.append(
            Annotation(
                box=(
                    patches[0][0] * 16.0,
                    patches[0][1] * 16.0,
                    patches[0][0] * 16.0,
                    patches[0][1] * 16.0,
                ),
                label=label,
                patches=patches,
            )
        )
    return anns
