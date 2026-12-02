import numpy as np
import pytest

from satfinder.eval.datasets import (
    EvalSet,
    PatchGrid,
    geographic_split,
    labels_from_fraction,
    object_patches,
    rasterize_fraction,
)
from satfinder.imagery.geo import global_px_to_lonlat

GRID = PatchGrid(px0=1000, py0=2000, w=20, h=12)


def square(px0: float, py0: float, px1: float, py1: float) -> list[list[tuple[float, float]]]:
    """Polygon whose corners are given in (fractional) patch coordinates of the global grid."""
    corners = [(px0, py0), (px1, py0), (px1, py1), (px0, py1), (px0, py0)]
    return [[global_px_to_lonlat(x * 16, y * 16, 18) for x, y in corners]]


def test_fraction_of_aligned_and_partial_patches() -> None:
    f = rasterize_fraction([square(1002, 2003, 1005, 2005)], GRID)  # exactly 3x2 patches
    assert f.shape == (12, 20)
    assert f[3:5, 2:5].min() == pytest.approx(1.0, abs=1e-4) and f.sum() == pytest.approx(
        6, abs=1e-3
    )
    assert f[3:5, 5].max() == 0 and f[2, 2:5].max() == 0  # exact: no spill-over to the neighbours
    half = rasterize_fraction(
        [square(1002.5, 2003.1, 1004.5, 2003.9)], GRID
    )  # x 1002.5..1004.5, y 2003.1..2003.9
    assert half[3, 2] == pytest.approx(0.4, abs=1e-3) and half[3, 3] == pytest.approx(0.8, abs=1e-3)
    assert half[3, 4] == pytest.approx(0.4, abs=1e-3) and half.sum() == pytest.approx(1.6, abs=1e-3)


def test_small_objects_are_exact_and_large_ones_are_close() -> None:
    for size in (0.1, 0.3, 0.6, 2.0):  # a pool-sized object is a fraction of one patch
        f = rasterize_fraction([square(1002.2, 2003.2, 1002.2 + size, 2003.2 + size)], GRID)
        assert f.sum() == pytest.approx(size * size, rel=1e-3)
    big = rasterize_fraction(
        [square(1001.3, 2001.7, 1017.9, 2010.4)], GRID
    )  # >400 cells? 17x9=153 -> exact path
    assert big.sum() == pytest.approx(16.6 * 8.7, rel=1e-3)
    wide = PatchGrid(px0=0, py0=0, w=3000, h=100)  # > 400 cells -> supersampled raster path
    poly = [
        [
            global_px_to_lonlat(x * 16, y * 16, 18)
            for x, y in [(10.3, 10.3), (2510.7, 10.3), (2510.7, 60.9), (10.3, 60.9), (10.3, 10.3)]
        ]
    ]
    assert rasterize_fraction([poly], wide).sum() == pytest.approx(
        2500.4 * 50.6, rel=0.01
    )  # within 1 %


def test_holes_and_union() -> None:
    outer = square(1002, 2002, 1008, 2008)[0]
    hole = square(1004, 2004, 1006, 2006)[0]
    f = rasterize_fraction([[outer, hole]], GRID)
    assert f[2, 2] == pytest.approx(1.0, abs=1e-3) and f[4:6, 4:6].max() == pytest.approx(
        0.0, abs=1e-3
    )  # the hole
    union = rasterize_fraction(
        [square(1002, 2002, 1004, 2004), square(1003, 2002, 1006, 2004)], GRID
    )
    assert (
        union.sum() > 8 - 1e-3
    )  # overlaps are summed and capped per patch at 1: exceeds the true union area
    assert (
        rasterize_fraction(
            [square(1002, 2002, 1004, 2004), square(1002, 2002, 1004, 2004)], GRID
        ).max()
        == 1.0
    )


def test_label_thresholds() -> None:
    frac = np.array([0.0, 0.04, 0.05, 0.2, 0.29, 0.3, 1.0], np.float32)
    assert labels_from_fraction(frac).tolist() == [0, 0, -1, -1, -1, 1, 1]


def test_object_patches_and_tiny_objects() -> None:
    idx = object_patches(square(1002, 2003, 1005, 2005), GRID)
    ys, xs = np.divmod(idx, GRID.w)
    assert sorted(zip(xs.tolist(), ys.tolist(), strict=True)) == [
        (x, y) for x in (2, 3, 4) for y in (3, 4)
    ]
    tiny = object_patches(
        square(1002.4, 2003.4, 1002.7, 2003.7), GRID
    )  # 9 % of one patch -> too small
    assert len(tiny) == 0
    small = object_patches(square(1002.2, 2003.2, 1002.8, 2003.8), GRID)  # 36 % -> kept
    assert len(small) == 1
    assert len(object_patches(square(5000, 5000, 5001, 5001), GRID)) == 0  # outside the grid


def test_geographic_split_has_a_gutter() -> None:
    train, test = geographic_split(GRID, test_fraction=0.4, gutter=4)
    assert not (train & test).any()
    cols_train, cols_test = np.flatnonzero(train[0]), np.flatnonzero(test[0])
    assert cols_train.max() < cols_test.min() - 3  # >= gutter apart
    assert 0.25 < test.mean() < 0.45 and train.mean() > 0.4


def test_save_load_roundtrip(tmp_path) -> None:
    train, test = geographic_split(GRID)
    labels = {
        "pool": labels_from_fraction(rasterize_fraction([square(1002, 2003, 1005, 2005)], GRID)),
        "water": np.zeros((12, 20), np.int8),
    }
    objs = {"pool": [object_patches(square(1002, 2003, 1005, 2005), GRID)], "water": []}
    es = EvalSet(GRID, labels, objs, train, test)
    es.save(tmp_path / "e.npz")
    back = EvalSet.load(tmp_path / "e.npz")
    assert back.grid == GRID and back.categories == ["pool", "water"]
    np.testing.assert_array_equal(back.labels["pool"], labels["pool"])
    assert [o.tolist() for o in back.objects["pool"]] == [
        o.tolist() for o in objs["pool"]
    ] and back.objects["water"] == []
    np.testing.assert_array_equal(back.train, train)


def small_set() -> EvalSet:
    lab = labels_from_fraction(rasterize_fraction([square(1002, 2003, 1005, 2005)], GRID))
    obj = object_patches(square(1002, 2003, 1005, 2005), GRID)
    train, test = geographic_split(GRID, gutter=2)
    complete = np.ones((GRID.h, GRID.w), bool)
    return EvalSet(GRID, {"pool": lab}, {"pool": [obj]}, train, test, complete, {"pool": "object"})


def test_validate_accepts_a_consistent_set_and_roundtrips_mask_and_kind(tmp_path) -> None:
    es = small_set()
    es.complete[:, -3:] = False  # e.g. outside the city boundary
    es.labels["pool"][:, -3:] = -1
    es.test &= es.complete
    es.validate()
    es.save(tmp_path / "e.npz")
    back = EvalSet.load(tmp_path / "e.npz")  # load validates
    np.testing.assert_array_equal(back.complete, es.complete)
    assert back.kind("pool") == "object" and back.kind("unknown") == "object"


@pytest.mark.parametrize(
    "breakage",
    [
        "overlap",
        "outside_complete",
        "label_outside",
        "object_outside",
        "object_on_negative",
        "shape",
    ],
)
def test_validate_rejects_inconsistent_sets(breakage) -> None:
    es = small_set()
    if breakage == "overlap":
        es.test[0, 0] = es.train[0, 0] = True
    elif breakage == "outside_complete":
        es.complete[:, :] = False
        es.labels["pool"][:] = -1
    elif breakage == "label_outside":
        es.complete[0, 0] = False
        es.train[0, 0] = es.test[0, 0] = False
    elif breakage == "object_outside":
        es.objects["pool"] = [np.array([GRID.w * GRID.h])]
    elif breakage == "object_on_negative":
        es.objects["pool"] = [np.array([0])]  # patch (0, 0) is background
    elif breakage == "shape":
        es.train = es.train[:, :-1]
    with pytest.raises(ValueError):
        es.validate()


def test_eval_config_lists_categories_and_disjoint_areas() -> None:
    from satfinder.eval.datasets import load_eval_config

    cfg = load_eval_config("vienna")
    assert "swimming_pool" not in cfg.evaluated() and "water_body" in cfg.evaluated()
    assert cfg.categories["water_body"].kind == "area"
    boxes = [a.bbox for a in cfg.areas.values()]
    for i, a in enumerate(boxes):  # held-out areas must not overlap
        for b in boxes[i + 1 :]:
            assert a.max_lon <= b.min_lon or b.max_lon <= a.min_lon or a.max_lat <= b.min_lat or b.max_lat <= a.min_lat  # fmt: skip
    with pytest.raises(FileNotFoundError):
        load_eval_config("nope")
