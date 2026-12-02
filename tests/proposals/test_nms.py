import math

import pytest

from satfinder.proposals.base import Candidate
from satfinder.proposals.nms import exclude_labeled, iou, nms, rank, select


def cand(
    px0: int, py0: int, w: int = 2, h: int = 2, score: float = 0.8, expand: int = 1
) -> Candidate:
    px1, py1 = px0 + w, py0 + h
    return Candidate(
        id=f"{px0}_{py0}_{px1}_{py1}",
        px0=px0, py0=py0, px1=px1, py1=py1,
        box=((px0 - expand) * 16.0, (py0 - expand) * 16.0, (px1 + expand) * 16.0, (py1 + expand) * 16.0),
        cx=(px0 + w / 2) * 16.0, cy=(py0 + h / 2) * 16.0, lon=0.0, lat=0.0,
        area=w * h, max=score, mean=score, score=score,
    )  # fmt: skip


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_rank_is_by_score_then_id() -> None:
    a, b, c = cand(0, 0, score=0.7), cand(50, 0, score=0.9), cand(20, 0, score=0.9)
    assert [x.id for x in rank([a, b, c])] == [c.id, b.id, a.id]  # tie 0.9: "20_.." < "50_.."


def test_nms_min_distance_keeps_the_best_of_close_candidates() -> None:
    near_best, near_worse, far = (
        cand(10, 10, score=0.9),
        cand(12, 10, score=0.8),
        cand(40, 10, score=0.7),
    )
    out = nms([near_worse, far, near_best], min_distance_px=48)
    assert [c.id for c in out] == [near_best.id, far.id]  # centroids 32 px apart -> suppressed
    # property: no two returned candidates are within the radius
    for i, a in enumerate(out):
        for b in out[i + 1 :]:
            assert math.hypot(a.cx - b.cx, a.cy - b.cy) >= 48


def test_nms_iou_suppresses_large_overlapping_boxes_even_if_centroids_differ() -> None:
    big_a, big_b = (
        cand(0, 0, 20, 20, score=0.9),
        cand(5, 5, 20, 20, score=0.8),
    )  # centroids 80 px apart
    assert [c.id for c in nms([big_b, big_a], min_distance_px=48, iou_thr=0.3)] == [big_a.id]
    assert len(nms([big_b, big_a], min_distance_px=48, iou_thr=0.9)) == 2


def test_nms_top_k() -> None:
    cs = [cand(i * 20, 0, score=1 - i / 10) for i in range(6)]
    assert [c.px0 for c in nms(cs, k=3)] == [0, 20, 40]


def test_labeled_locations_never_reappear() -> None:
    pos, other = cand(10, 10), cand(100, 100)
    labeled = [
        (10 * 16 + 5.0, 10 * 16 + 5.0, 10 * 16 + 20.0, 10 * 16 + 20.0)
    ]  # inside the first candidate
    assert [c.id for c in exclude_labeled([pos, other], labeled)] == [other.id]
    assert [c.id for c in select([pos, other], labeled)] == [other.id]


def test_padding_of_a_candidate_does_not_hide_its_neighbour() -> None:
    a = cand(10, 10, 2, 2)  # hit region x 160..192
    nb = cand(
        12, 10, 2, 2
    )  # adjacent hit region x 192..224 (its expanded box overlaps `a`'s padding)
    labeled = [(a.box[0], a.box[1], a.box[2], a.box[3])]  # a user labelled the *expanded* box of a
    assert [
        c.id for c in exclude_labeled([nb], labeled)
    ] == []  # overlaps the labelled box -> excluded
    labeled_tight = [(160.0, 160.0, 192.0, 192.0)]
    assert [c.id for c in exclude_labeled([nb], labeled_tight)] == [
        nb.id
    ]  # tight-box label leaves nb alone


def test_select_pipeline_order() -> None:
    cs = [
        cand(0, 0, score=0.95),
        cand(1, 0, score=0.9),
        cand(30, 0, score=0.8),
        cand(60, 0, score=0.7),
    ]
    labeled = [(30 * 16.0, 0.0, 32 * 16.0, 2 * 16.0)]
    assert [c.px0 for c in select(cs, labeled, k=10)] == [0, 60]  # 1 suppressed by NMS, 30 labelled
