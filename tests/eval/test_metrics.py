import numpy as np
import pytest

from satfinder.eval.metrics import (
    average_precision,
    ndcg_at_k,
    object_recall_at_k,
    precision_at_k,
    rbo,
    recall_at_k,
    spearman_top,
    topk_overlap,
)


def test_average_precision_hand_computed() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    labels = np.array([1, 0, 1, 0, 1])  # ranks of positives: 1, 3, 5 -> (1/1 + 2/3 + 3/5) / 3
    assert average_precision(scores, labels) == pytest.approx((1 + 2 / 3 + 3 / 5) / 3)
    assert average_precision(scores, np.array([1, 1, 1, 0, 0])) == 1.0  # perfect ranking
    assert average_precision(scores, np.array([0, 0, 0, 1, 1])) == pytest.approx(
        (1 / 4 + 2 / 5) / 2
    )
    assert np.isnan(average_precision(scores, np.zeros(5)))  # no positives


def test_ignored_items_are_dropped_and_nonfinite_items_count_as_not_retrieved() -> None:
    scores = np.array([0.99, 0.9, 0.8, np.nan, 0.5])
    labels = np.array(
        [-1, 1, 0, 1, 1]
    )  # the first is "don't care"; the NaN positive was not retrieved
    # ranking: 0.9(+) 0.8(-) 0.5(+) | NaN(+, missed) -> AP = (1 + 2/3 + 0) / 3
    assert average_precision(scores, labels) == pytest.approx((1 + 2 / 3) / 3)
    assert precision_at_k(scores, labels, 2) == pytest.approx(0.5)
    assert precision_at_k(scores, labels, 4) == pytest.approx(0.5)  # the missed item is no hit
    assert recall_at_k(scores, labels, 4) == pytest.approx(2 / 3)


def test_reranking_a_shortlist_never_beats_full_scoring() -> None:
    rng = np.random.default_rng(0)
    labels = (rng.random(5000) < 0.02).astype(int)
    full = labels * 1.0 + rng.normal(0, 0.8, 5000)  # a decent scorer
    stage1 = labels * 0.5 + rng.normal(0, 0.8, 5000)  # a worse first stage
    short = np.argsort(-stage1)[:300]
    rr = np.full(5000, -np.inf)
    rr[short] = full[short]
    assert average_precision(rr, labels) <= average_precision(full, labels)
    assert recall_at_k(rr, labels, 1000) <= recall_at_k(full, labels, 1000)


def test_precision_recall_at_k() -> None:
    scores = np.array([5, 4, 3, 2, 1.0])
    labels = np.array([1, 0, 1, 0, 1])
    assert precision_at_k(scores, labels, 3) == pytest.approx(2 / 3)
    assert recall_at_k(scores, labels, 3) == pytest.approx(2 / 3)
    assert recall_at_k(scores, labels, 5) == 1.0 and recall_at_k(
        scores, labels, 1
    ) == pytest.approx(1 / 3)


def test_object_recall_counts_objects_not_patches() -> None:
    scores = np.array([9, 8, 7, 1, 1, 6.0])
    objects = [np.array([0, 1]), np.array([3]), np.array([2, 5])]
    assert object_recall_at_k(scores, objects, 1) == pytest.approx(
        1 / 3
    )  # only object 0 has a patch in the top 1
    assert object_recall_at_k(scores, objects, 4) == pytest.approx(
        2 / 3
    )  # object 1 still missing (index 3 ranks 5th)
    assert object_recall_at_k(scores, objects, 6) == 1.0


def test_agreement_metrics_identity_is_perfect() -> None:
    ref = np.random.default_rng(0).standard_normal(500)
    assert topk_overlap(ref, ref, 50) == 1.0
    assert spearman_top(ref, ref, 100) == pytest.approx(1.0)
    assert ndcg_at_k(ref, ref, 20) == pytest.approx(1.0)
    order = list(np.argsort(-ref)[:30])
    assert rbo(order, order) == pytest.approx(1.0)


def test_agreement_metrics_hand_computed() -> None:
    ref = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1.0])
    comp = np.array([10, 9, 1, 7, 8, 5, 4, 3, 2, 6.0])  # items 2 and 9 displaced
    assert topk_overlap(comp, ref, 3) == pytest.approx(
        2 / 3
    )  # comp top-3 = {0,1,4}, ref top-3 = {0,1,2}
    assert topk_overlap(comp, ref, 5) == pytest.approx(4 / 5)  # {0,1,4,3,9->6?} -> see below
    # reversed ranking has no overlap with the reference top-k and negative correlation
    assert topk_overlap(-ref, ref, 3) == 0.0 and spearman_top(-ref, ref, 10) == pytest.approx(-1.0)
    assert ndcg_at_k(-ref, ref, 3) < 0.3
    assert rbo([0, 1, 2], [0, 1, 2]) == 1.0 and rbo([0, 1, 2], [3, 4, 5]) == 0.0
    assert 0 < rbo([0, 1, 2, 3], [1, 0, 3, 2]) < 1


def test_ties_are_stable() -> None:
    s = np.zeros(6)
    assert list(np.argsort(-s, kind="stable")) == [0, 1, 2, 3, 4, 5]
    assert precision_at_k(s, np.array([1, 0, 1, 0, 0, 0]), 2) == pytest.approx(0.5)
