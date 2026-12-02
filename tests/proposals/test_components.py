import numpy as np
import pytest

from satfinder.proposals.base import PatchHits
from satfinder.proposals.components import ConnectedComponentsEngine, connected_labels

Z = 18


def hits(*pts: tuple[int, int, float]) -> PatchHits:
    a = np.array(pts, dtype=np.float64).reshape(-1, 3)
    return PatchHits(a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2].astype(np.float32))


def blob(x0: int, y0: int, w: int, h: int, s: float = 0.9) -> list[tuple[int, int, float]]:
    return [(x, y, s) for y in range(y0, y0 + h) for x in range(x0, x0 + w)]


def test_labels_two_separate_blobs() -> None:
    h = hits(*blob(10, 10, 3, 2), *blob(20, 10, 2, 2))
    lab = connected_labels(h.px, h.py)
    assert len(set(lab)) == 2
    assert len(set(lab[:6])) == 1 and len(set(lab[6:])) == 1


def test_diagonal_touch_depends_on_connectivity() -> None:
    h = hits((5, 5, 0.9), (6, 6, 0.9), (7, 7, 0.9))
    assert len(set(connected_labels(h.px, h.py, 8))) == 1
    assert len(set(connected_labels(h.px, h.py, 4))) == 3
    anti = hits((5, 6, 0.9), (6, 5, 0.9))  # anti-diagonal needs the (-1, +1) neighbour
    assert len(set(connected_labels(anti.px, anti.py, 8))) == 1


def test_empty_and_single() -> None:
    eng = ConnectedComponentsEngine()
    assert eng.propose(PatchHits.empty(), zoom=Z) == []
    (c,) = eng.propose(hits((100, 200, 0.8)), zoom=Z)
    assert (c.px0, c.py0, c.px1, c.py1, c.area) == (100, 200, 101, 201, 1)
    assert c.box == (99 * 16, 199 * 16, 102 * 16, 202 * 16)  # tight box + 1 patch expansion
    assert (c.cx, c.cy) == (100.5 * 16, 200.5 * 16) and c.max == c.mean == c.score == pytest.approx(
        0.8
    )


def test_expected_candidates_stats_and_order() -> None:
    a = blob(10, 10, 3, 2, 0.9)  # 6 patches
    a[0] = (10, 10, 0.99)  # one strong patch -> max 0.99
    b = blob(50, 40, 2, 2, 0.7)  # 4 patches
    cands = ConnectedComponentsEngine(expand=0).propose(hits(*a, *b), zoom=Z)
    assert [c.area for c in cands] == [6, 4]  # sorted by score (max) descending
    ca, cb = cands
    assert (ca.px0, ca.py0, ca.px1, ca.py1) == (10, 10, 13, 12)
    assert ca.max == pytest.approx(0.99) and ca.mean == pytest.approx((0.99 + 5 * 0.9) / 6)
    assert ca.box == (160.0, 160.0, 208.0, 192.0)
    assert cb.score == pytest.approx(0.7) and cb.id == "50_40_52_42"
    assert -180 < ca.lon < 180 and -90 < ca.lat < 90


def test_rank_by_mean_and_sum_change_order() -> None:
    big_weak = blob(0, 0, 4, 4, 0.6)  # 16 patches, max 0.6, sum 9.6
    small_strong = [(30, 30, 0.95), (31, 30, 0.95)]  # 2 patches, max 0.95, sum 1.9
    h = hits(*big_weak, *small_strong)
    assert ConnectedComponentsEngine(rank_by="max").propose(h, zoom=Z)[0].area == 2
    assert ConnectedComponentsEngine(rank_by="mean").propose(h, zoom=Z)[0].area == 2
    assert ConnectedComponentsEngine(rank_by="sum").propose(h, zoom=Z)[0].area == 16


def test_min_and_max_area() -> None:
    h = hits(*blob(0, 0, 1, 1), *blob(10, 0, 3, 3), *blob(30, 0, 10, 10))
    areas = lambda **kw: sorted(c.area for c in ConnectedComponentsEngine(**kw).propose(h, zoom=Z))  # noqa: E731
    assert areas() == [1, 9, 100]
    assert areas(min_area=2) == [9, 100]
    assert areas(max_area=50) == [1, 9]


def test_component_crossing_block_and_tile_borders_stays_one_candidate() -> None:
    # patches 127|128 straddle a block border (128 patches/block) and 15|16 a tile border
    h = hits(*blob(126, 14, 4, 4), *blob(15, 100, 3, 1))
    cands = ConnectedComponentsEngine().propose(h, zoom=Z)
    assert sorted(c.area for c in cands) == [3, 16]
    big = next(c for c in cands if c.area == 16)
    assert (big.px0, big.px1) == (126, 130)


def test_documented_limitations_merge_and_fragment() -> None:
    # two adjacent objects (no gap) merge into one candidate ...
    merged = ConnectedComponentsEngine().propose(hits(*blob(0, 0, 3, 3), *blob(3, 0, 3, 3)), zoom=Z)
    assert len(merged) == 1 and merged[0].area == 18
    # ... and one object with a one-patch gap splits into two
    split = ConnectedComponentsEngine().propose(hits(*blob(0, 0, 3, 3), *blob(4, 0, 3, 3)), zoom=Z)
    assert len(split) == 2


def test_from_dense_ignores_nan_and_applies_offset() -> None:
    s = np.full((4, 5), np.nan, np.float32)
    s[1, 2], s[2, 3], s[3, 4] = 0.9, 0.5, 0.95
    h = PatchHits.from_dense(s, px0=1000, py0=2000, min_score=0.8)
    assert sorted(zip(h.px.tolist(), h.py.tolist(), strict=True)) == [(1002, 2001), (1004, 2003)]


def test_large_random_hits_run_fast() -> None:
    rng = np.random.default_rng(0)
    n = 300_000
    px, py = rng.integers(0, 2_300_000, n), rng.integers(1_400_000, 1_500_000, n)
    lab = connected_labels(px, py)
    assert lab.shape == (n,) and lab.max() > n // 2  # mostly isolated patches


def test_candidate_patches_are_the_hits_and_subsampled_when_large() -> None:
    small = ConnectedComponentsEngine().propose(hits(*blob(10, 10, 3, 2)), zoom=Z)[0]
    assert sorted(small.patches) == sorted((x, y) for y in (10, 11) for x in (10, 11, 12))
    big = ConnectedComponentsEngine().propose(hits(*blob(0, 0, 50, 40)), zoom=Z)[
        0
    ]  # 2000 hit patches
    assert big.area == 2000 and 0 < len(big.patches) <= 400
    assert set(big.patches) <= {(x, y) for y in range(40) for x in range(50)}
    assert big.to_dict()["patches"][0] == list(big.patches[0])


def test_ranked_equals_propose_then_select() -> None:
    """``ranked`` (vectorised exclusion, lazy candidates) + ``nms_ranked`` gives exactly what
    ``propose`` + ``select`` gives, including ties and labelled boxes (points and boxes)."""
    import numpy as np

    from satfinder.proposals.base import PatchHits
    from satfinder.proposals.components import ConnectedComponentsEngine
    from satfinder.proposals.nms import exclude_labeled, intersects, nms_ranked, select

    rng = np.random.default_rng(0)
    n = 4000
    px, py = rng.integers(0, 300, n), rng.integers(0, 200, n)
    score = np.round(0.1 + 0.9 * rng.random(n), 2).astype(np.float32)  # rounded: many ties
    hits = PatchHits(px.astype(np.int64), py.astype(np.int64), score)
    labeled = [
        (800.0, 800.0, 800.0, 800.0),
        (1600.0, 400.0, 2000.0, 900.0),
        (16.0, 16.0, 48.0, 40.0),
    ]
    for rank_by in ("max", "mean", "sum"):
        for min_area, max_area in ((1, None), (2, 30)):
            eng = ConnectedComponentsEngine(min_area=min_area, max_area=max_area, rank_by=rank_by)
            raw = eng.propose(hits, zoom=18)
            for k in (5, 100):
                want = select(raw, labeled, k=k, min_distance_px=48.0, iou_thr=0.3)
                n_raw, it = eng.ranked(hits, zoom=18, exclude=labeled)
                got = nms_ranked(it, 48.0, 0.3, k)
                assert n_raw == len(raw)
                assert got == want
    # the vectorised exclusion equals the pairwise rule
    tight = lambda c: (c.px0 * 16.0, c.py0 * 16.0, c.px1 * 16.0, c.py1 * 16.0)  # noqa: E731
    naive = [c for c in raw if not any(intersects(tight(c), b) for b in labeled)]
    assert exclude_labeled(raw, labeled) == naive
    assert len(naive) < len(raw)
