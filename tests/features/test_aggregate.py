import json
from pathlib import Path

import numpy as np
import pytest

from satfinder.features.aggregate import aggregate, aggregate_many, box_patch_weights
from satfinder.features.schema import FeatureSchema
from satfinder.features.store import FeatureStore

D = 6
P = 16  # patch size


@pytest.fixture()
def store(tmp_path: Path) -> FeatureStore:
    """2x1 blocks of 1 tile (16x16 patches): block (0,0) and (1,0); block (2,0) is absent.

    Patch (x, y) has the unit vector e_{(x + y) % D} scaled by 1 + (x % 3) (varying norms)."""
    s = FeatureSchema(dim=D, block_tiles=1)
    root = tmp_path / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    with (root / "blocks.jsonl").open("w") as f:
        for bx in range(2):
            blk = np.zeros((16, 16, D), np.float16)
            for y in range(16):
                for x in range(16):
                    gx = bx * 16 + x
                    blk[y, x, (gx + y) % D] = 1 + gx % 3
            np.save(root / "z18" / f"{bx}_0.npy", blk)
            f.write(json.dumps({"bx": bx, "by": 0, "valid": [1]}) + "\n")
    return FeatureStore(root)


def e(i: int) -> np.ndarray:
    v = np.zeros(D, np.float32)
    v[i % D] = 1
    return v


def test_weights_sum_to_one_and_follow_overlap() -> None:
    px0, py0, w = box_patch_weights(
        (8, 8, 40, 24), P
    )  # spans 3x2 patches, partially covering the edges
    assert (px0, py0) == (0, 0) and w.shape == (2, 3)
    assert w.sum() == pytest.approx(1)
    # areas: x overlaps 8, 16, 8 ; y overlaps 8, 8  ->  corner patches 64, middle patches 128 (of 512 total)
    np.testing.assert_allclose(w, np.array([[64, 128, 64], [64, 128, 64]]) / 512)


def test_point_selects_the_containing_patch(store: FeatureStore) -> None:
    a = aggregate(
        (5 * P + 3.0, 2 * P + 9.0, 5 * P + 3.0, 2 * P + 9.0), store
    )  # degenerate box = click
    np.testing.assert_allclose(a.vector, e(5 + 2))
    assert (a.n_patches, a.valid_fraction) == (1, 1.0)


def test_sub_patch_box_is_one_patch(store: FeatureStore) -> None:
    a = aggregate((3 * P + 2, 4 * P + 2, 3 * P + 10, 4 * P + 10), store)
    np.testing.assert_allclose(a.vector, e(3 + 4))
    assert a.n_patches == 1


def test_multi_patch_box_is_weighted_mean_of_unit_vectors(store: FeatureStore) -> None:
    # box covers patches x 0..1, y 0 with weights 3/4 and 1/4 (box x: 4..24 -> overlaps 12 and 8 of 20)
    a = aggregate((4, 0, 24, 16), store)
    expect = 0.6 * e(0) + 0.4 * e(
        1
    )  # patch (0,0)->e0, patch (1,0)->e1; norms (1 vs 2) must not matter
    np.testing.assert_allclose(a.vector, expect / np.linalg.norm(expect), atol=1e-5)
    assert np.linalg.norm(a.vector) == pytest.approx(1)


def test_box_crossing_block_border_uses_both_blocks(store: FeatureStore) -> None:
    # blocks are 16 patches wide: box over patches x 15..16 (one in each block), y 0
    a = aggregate((15 * P, 0, 17 * P, P), store)
    expect = e(15) + e(16)
    np.testing.assert_allclose(a.vector, expect / np.linalg.norm(expect), atol=1e-5)
    assert a.n_patches == 2 and a.valid_fraction == 1.0


def test_missing_patches_are_ignored_and_reported(store: FeatureStore) -> None:
    # patches x 31..32: x=31 exists (block 1), x=32 is in the absent block 2
    a = aggregate((31 * P, 0, 33 * P, P), store)
    np.testing.assert_allclose(a.vector, e(31))
    assert a.valid_fraction == pytest.approx(0.5)
    with pytest.raises(LookupError):
        aggregate((40 * P, 0, 42 * P, P), store)  # nothing extracted there


def test_huge_boxes_are_subsampled_not_rejected(store: FeatureStore) -> None:
    # a 1x31 patch strip at y=0, columns 0..30 (all extracted); max_patches=8 -> stride 4 samples x = 0,4,8,...,28
    a = aggregate((0, 0, 31 * P, P), store, max_patches=8)
    expect = sum(e(x) for x in range(0, 31, 4))
    np.testing.assert_allclose(a.vector, expect / np.linalg.norm(expect), atol=1e-5)
    assert a.n_patches == 31 and a.valid_fraction == pytest.approx(1.0)
    # without the limit the same strip uses every patch
    full = aggregate((0, 0, 31 * P, P), store, max_patches=64)
    np.testing.assert_allclose(
        full.vector,
        sum(e(x) for x in range(31)) / np.linalg.norm(sum(e(x) for x in range(31))),
        atol=1e-5,
    )


def test_subsampling_is_exact_on_uniform_regions(store: FeatureStore) -> None:
    # patches with the same (x + y) % D have the same vector; a 6x6 diagonal-periodic region sampled at stride 6 hits one class only
    big = aggregate((0, 0, 6 * P, 6 * P), store, max_patches=1)
    assert np.linalg.norm(big.vector) == pytest.approx(1)


def test_absurd_boxes_are_rejected(store: FeatureStore) -> None:
    with pytest.raises(ValueError, match="smaller region"):
        aggregate((0, 0, 5000 * P, 5000 * P), store)


def test_aggregate_many(store: FeatureStore) -> None:
    vs = aggregate_many([(0, 0, 0, 0), (P, 0, P, 0)], store)
    assert len(vs) == 2 and all(v.shape == (D,) for v in vs)


def test_aggregate_patches_uses_exactly_the_given_patches(store: FeatureStore) -> None:
    from satfinder.features.aggregate import aggregate_patches, vector_for

    # an L-shaped region: its bounding box (x 0..3, y 0..3) would also contain unrelated patches
    cells = [(0, 0), (1, 0), (2, 0), (0, 1), (0, 2)]
    a = aggregate_patches(cells, store)
    expect = sum(e(x + y) for x, y in cells)
    np.testing.assert_allclose(a.vector, expect / np.linalg.norm(expect), atol=1e-5)
    assert a.valid_fraction == 1.0 and a.n_patches == 5
    bbox = aggregate((0, 0, 3 * P, 3 * P), store).vector
    assert not np.allclose(
        a.vector, bbox, atol=1e-3
    )  # the box would have included the background cells
    np.testing.assert_allclose(vector_for((0, 0, 3 * P, 3 * P), cells, store), a.vector)
    np.testing.assert_allclose(vector_for((0, 0, 3 * P, 3 * P), None, store), bbox)
    # missing patches are skipped and reported
    assert aggregate_patches([(0, 0), (500, 500)], store).valid_fraction == 0.5
    with pytest.raises(LookupError):
        aggregate_patches([(500, 500)], store)
