import json
from pathlib import Path

import numpy as np
import pytest

from satfinder.annotations.models import Annotation
from satfinder.features.schema import FeatureSchema
from satfinder.features.store import FeatureStore
from satfinder.retrieval.linear import (
    LogisticRetriever,
    annotation_features,
    build_training_set,
    fit_logistic,
    sigmoid,
)
from satfinder.retrieval.prototypes import build_query, cosine_scores

D = 16
P = 16


def make_store(tmp_path: Path, full: np.ndarray) -> FeatureStore:
    """``full`` is (H, W, D) with H, W multiples of 16; one block per 16x16 patches."""
    s = FeatureSchema(dim=D, block_tiles=1)
    root = tmp_path / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    with (root / "blocks.jsonl").open("w") as f:
        for by in range(full.shape[0] // 16):
            for bx in range(full.shape[1] // 16):
                np.save(
                    root / "z18" / f"{bx}_{by}.npy",
                    full[by * 16 : (by + 1) * 16, bx * 16 : (bx + 1) * 16].astype(np.float16),
                )
                f.write(json.dumps({"bx": bx, "by": by, "valid": [1]}) + "\n")
    return FeatureStore(root)


def e(*pairs: tuple[int, float]) -> np.ndarray:
    v = np.zeros(D, np.float32)
    for i, c in pairs:
        v[i] = c
    return v / np.linalg.norm(v)


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(labels[order])
    return float((hits / np.arange(1, len(order) + 1))[labels[order] == 1].mean())


@pytest.fixture()
def multimodal(tmp_path: Path):
    """Positives are two orthogonal clusters (e0, e1); the confuser 'water' lies closer to their mean
    direction than either cluster does. Background is random noise orthogonal to e0..e2."""
    rng = np.random.default_rng(0)
    bg = rng.standard_normal((64, 64, D)).astype(np.float32)
    bg[..., :3] = 0
    bg /= np.linalg.norm(bg, axis=-1, keepdims=True)
    full = bg.copy()
    gt = np.zeros((64, 64), int)
    kinds = {}
    for i, (kind, vec) in enumerate(
        [("p1", e((0, 1))), ("p2", e((1, 1))), ("water", e((0, 0.64), (1, 0.64), (2, 0.44)))]
    ):
        for j in range(6):
            y0, x0 = 4 + 10 * j, 4 + 18 * i
            full[y0 : y0 + 3, x0 : x0 + 3] = (
                vec + rng.standard_normal((3, 3, D)).astype(np.float32) * 0.03
            )
            gt[y0 : y0 + 3, x0 : x0 + 3] = kind != "water"
            kinds.setdefault(kind, []).append((x0, y0))
    full *= 5.8
    return make_store(tmp_path, full), gt, kinds


def ann(kind_cells, label: str) -> Annotation:
    (x0, y0) = kind_cells
    return Annotation(
        box=(x0 * P, y0 * P, (x0 + 3) * P, (y0 + 3) * P),
        label=label,
        patches=[(x0 + i, y0 + j) for i in range(3) for j in range(3)],
    )


def test_matches_sklearn_on_the_same_objective() -> None:
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(1)
    x = rng.standard_normal((300, 8))
    y = (x @ rng.standard_normal(8) + 0.5 * rng.standard_normal(300) > 0.3).astype(int)
    wt = rng.uniform(0.5, 3.0, 300)
    lam = 1e-2
    w, b, ok = fit_logistic(x.astype(np.float32), y, wt, lam, max_iter=1000)
    ref = sk.LogisticRegression(C=1.0 / (lam * wt.sum()), tol=1e-10, max_iter=5000).fit(
        x, y, sample_weight=wt
    )
    assert ok
    np.testing.assert_allclose(w, ref.coef_[0], atol=2e-3)
    assert b == pytest.approx(float(ref.intercept_[0]), abs=2e-3)


def test_sigmoid_is_stable() -> None:
    z = np.array([-1000.0, -5, 0, 5, 1000.0])
    out = sigmoid(z)
    assert np.isfinite(out).all() and out[0] == 0 and out[-1] == 1 and out[2] == 0.5


def test_training_set_weights_and_bookkeeping(multimodal) -> None:
    store, gt, kinds = multimodal
    anns = [
        ann(kinds["p1"][0], "pos"),
        ann(kinds["p2"][0], "pos"),
        ann(kinds["water"][0], "neg"),
        ann(kinds["water"][1], "uncertain"),
    ]
    ts = build_training_set(anns, store, n_background=500, explicit_neg_share=0.5)
    assert (ts.n_pos, ts.n_neg, ts.n_bg, ts.n_pos_ann, ts.n_neg_ann) == (18, 9, 500, 2, 1)
    assert ts.x.shape == (18 + 9 + 500, D) and np.allclose(
        np.linalg.norm(ts.x, axis=1), 1, atol=1e-3
    )
    pos_w, neg_w = ts.weight[ts.y == 1], ts.weight[ts.y == 0]
    assert pos_w.sum() == pytest.approx(1.0) and neg_w.sum() == pytest.approx(
        1.0
    )  # classes are balanced
    assert pos_w[:9].sum() == pytest.approx(
        pos_w[9:].sum()
    )  # each positive annotation counts equally
    assert neg_w[:9].sum() == pytest.approx(
        0.5
    )  # the user's negative holds half of the negative weight
    assert neg_w[9:].sum() == pytest.approx(0.5)  # the background the other half
    # without explicit negatives the background carries all of the negative weight, and vice versa
    only_bg = build_training_set(anns[:2], store, n_background=100)
    assert only_bg.weight[only_bg.y == 0].sum() == pytest.approx(1.0) and only_bg.n_neg == 0
    only_neg = build_training_set([anns[0], anns[2]], store, n_background=0)
    assert only_neg.n_bg == 0 and only_neg.weight[only_neg.y == 0].sum() == pytest.approx(1.0)
    with pytest.raises(LookupError):
        build_training_set([ann(kinds["water"][0], "neg")], store)


def test_a_single_explicit_negative_has_real_influence(multimodal) -> None:
    """Regression: with 4000 background patches one labelled negative used to carry ~0.25 % of the
    weight and was ignored. It must now pull its own look-alikes below the decision boundary."""
    store, gt, kinds = multimodal
    pos = [ann(kinds["p1"][0], "pos"), ann(kinds["p2"][0], "pos")]
    neg = ann(kinds["water"][0], "neg")
    lr = LogisticRetriever().fit(build_training_set(pos + [neg], store, n_background=4000))
    x0, y0 = kinds["water"][3]  # a *different* water object than the labelled one
    f, ok, inv = store.gather(np.array([x0 + 1]), np.array([y0 + 1]))
    assert lr.score_vectors(f[0].astype(np.float32))[()] < 0.2
    lr_no_neg = LogisticRetriever().fit(build_training_set(pos, store, n_background=4000))
    assert (
        lr_no_neg.score_vectors(f[0].astype(np.float32))[()]
        > lr.score_vectors(f[0].astype(np.float32))[()]
    )


def test_annotation_features_for_box_point_and_missing(multimodal) -> None:
    store, _, kinds = multimodal
    x0, y0 = kinds["p1"][0]
    f = annotation_features(
        Annotation(box=(x0 * P, y0 * P, (x0 + 2) * P, (y0 + 2) * P), label="pos"), store
    )
    assert f.shape == (4, D)  # 2x2 patches under the box
    assert annotation_features(
        Annotation(box=(x0 * P + 3, y0 * P + 3, x0 * P + 3, y0 * P + 3), label="pos"), store
    ).shape == (1, D)
    assert annotation_features(
        Annotation(box=(10**7, 10**7, 10**7, 10**7), label="pos"), store
    ).shape == (0, D)
    big = Annotation(box=(0, 0, 60 * P, 60 * P), label="pos")
    assert len(annotation_features(big, store, max_patches=100)) <= 100


def test_classifier_beats_prototype_on_a_multimodal_class(multimodal) -> None:
    store, gt, kinds = multimodal
    # the user labelled one object per positive cluster and two confusers
    anns = [
        ann(kinds["p1"][0], "pos"),
        ann(kinds["p2"][0], "pos"),
        ann(kinds["water"][0], "neg"),
        ann(kinds["water"][1], "neg"),
    ]
    full = np.zeros((64, 64, D), np.float32)
    for bx, by in store.block_ids():
        full[by * 16 : (by + 1) * 16, bx * 16 : (bx + 1) * 16] = store.block(bx, by)

    pos_vecs = [annotation_features(a, store).mean(0) for a in anns[:2]]
    q = build_query(pos_vecs, [annotation_features(a, store).mean(0) for a in anns[2:]], 0.5)
    ap_proto = average_precision(cosine_scores(full, q).ravel(), gt.ravel())

    lr = LogisticRetriever().fit(build_training_set(anns, store, n_background=2000))
    ap_lr = average_precision(lr.score_vectors(full).ravel(), gt.ravel())
    assert lr.info["converged"] and lr.info["train_ms"] < 5000
    assert ap_lr > 0.95, ap_lr
    assert ap_lr > ap_proto + 0.1, (ap_proto, ap_lr)


def test_scoring_paths_agree_and_scan_applies_the_threshold(multimodal) -> None:
    store, gt, kinds = multimodal
    anns = [ann(kinds["p1"][0], "pos"), ann(kinds["p2"][0], "pos"), ann(kinds["water"][0], "neg")]
    lr = LogisticRetriever().fit(build_training_set(anns, store, n_background=1000))
    blk = store.block(1, 1)
    np.testing.assert_allclose(
        lr.score_block(blk, store.inv_norms(1, 1)), lr.score_vectors(np.asarray(blk)), atol=2e-3
    )
    hits, applied = lr.scan(store, min_prob=0.5)
    assert applied == 0.5 and (hits.score >= 0.5).all()
    found = set(zip(hits.px.tolist(), hits.py.tolist(), strict=True))
    truth = {(x, y) for y, x in zip(*np.nonzero(gt), strict=True)}
    assert len(found & truth) / len(truth) > 0.95 and len(found - truth) < 0.05 * len(
        truth
    )  # precise and complete


def test_background_sampling_is_uniform_over_valid_patches(multimodal) -> None:
    store, _, _ = multimodal
    px, py = store.sample_patches(4000, np.random.default_rng(0))
    assert px.min() >= 0 and px.max() < 64 and py.max() < 64
    counts = np.bincount((py // 16) * 4 + px // 16, minlength=16)
    assert counts.min() > 150 and counts.max() < 350  # 4000/16 = 250 per block
    f, ok, inv = store.gather(px[:10], py[:10])
    assert ok.all() and f.shape == (10, D)
    assert not store.gather(np.array([10**6]), np.array([10**6]))[1].any()  # outside the store
