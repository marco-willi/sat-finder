"""make_default_store: an exact block subset of a codec store (option 2's default store)."""

from __future__ import annotations

import filecmp
import json
from pathlib import Path

import numpy as np
import pytest
from make_default_store import blocks_around, make_default_store, verify

from satfinder.features.codec_store import CodecStore, open_store
from satfinder.features.compress import compress_store
from satfinder.features.schema import FeatureSchema
from satfinder.features.store import FeatureStore

D = 24
BLOCKS = [
    (1, 2),
    (1, 23),
    (2, 2),
    (11, 2),
]  # 1_2 shares a prefix with 1_23 (and 11_2 ends like 1_2)


@pytest.fixture()
def codec_store(tmp_path: Path) -> Path:
    rng = np.random.default_rng(3)
    s = FeatureSchema(dim=D, block_tiles=1)
    root = tmp_path / "raw" / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    base = 2.0 * rng.standard_normal(D)
    with (root / "blocks.jsonl").open("w") as f:
        for bx, by in BLOCKS:
            blk = base + rng.standard_normal((16, 16, 6)) @ rng.standard_normal((6, D))
            np.save(root / "z18" / f"{bx}_{by}.npy", blk.astype(np.float16))
            f.write(json.dumps({"bx": bx, "by": by, "valid": [1]}) + "\n")
    spec = {"id": "t_pca12_int8v", "stages": ["l2norm", {"pca": {"dim": 12}}, {"int8": {"granularity": "vector"}}]}  # fmt: skip
    return compress_store(FeatureStore(root), spec, out_root=tmp_path / "c", fit_patches=800, log=lambda m: None)  # fmt: skip


def test_default_store_is_an_exact_subset(codec_store: Path, tmp_path: Path) -> None:
    keep = [(1, 2), (2, 2)]
    dst = make_default_store(codec_store, keep, tmp_path / "default")
    src = open_store(codec_store)
    b = verify(codec_store, dst, keep)
    assert isinstance(b, CodecStore) and dst.name == f"{src.schema.schema_id}__default"
    assert b.schema.schema_id == src.schema.schema_id and sorted(b.block_ids()) == keep
    for name in ("codec.json", "codec_state.npz"):
        assert filecmp.cmp(codec_store / name, dst / name, shallow=False)
    files = sorted(p.name for p in (dst / "z18").iterdir())
    assert "1_2.npy" in files and "1_2.scale.npy" in files and "1_2.invn.npy" in files
    assert not [f for f in files if f.startswith(("1_23", "11_2"))]  # no prefix-glob strays
    w = np.random.default_rng(0).standard_normal((12, 2)).astype(np.float32)
    for blk in keep:
        np.testing.assert_array_equal(b.block_dots(*blk, w), src.block_dots(*blk, w))
        np.testing.assert_array_equal(b.unit_dots(*blk, w), src.unit_dots(*blk, w))


def test_empty_and_unknown_block_lists_are_refused(codec_store: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="empty"):
        make_default_store(codec_store, [], tmp_path / "default")
    with pytest.raises(SystemExit, match="not in"):
        make_default_store(codec_store, [(9, 9)], tmp_path / "default")


def test_blocks_around_picks_the_nearest(codec_store: Path) -> None:
    from satfinder.imagery.geo import global_px_to_lonlat

    store = open_store(codec_store)
    lon, lat = global_px_to_lonlat(1.5 * 256, 2.5 * 256, 18)  # centre of block (1, 2)
    assert blocks_around(store, lat, lon, 1) == [(1, 2)]
    assert blocks_around(store, lat, lon, 2) == [(1, 2), (2, 2)]
