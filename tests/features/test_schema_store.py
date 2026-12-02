import json
from pathlib import Path

import numpy as np
import pytest

from satfinder.features.schema import (
    FeatureSchema,
    SchemaMismatchError,
    block_of_tile,
    block_tile_range,
)
from satfinder.features.store import FeatureStore


def test_schema_defaults_and_derived_geometry() -> None:
    s = FeatureSchema()
    assert (s.block_px, s.block_patches, s.margin_px) == (2048, 128, 128)
    assert s.schema_id.startswith("original_large_patch16_dinov3_z18_w512c256_fp16_")


def test_schema_id_changes_with_any_field() -> None:
    base = FeatureSchema()
    ids = {base.schema_id}
    for change in [
        {"zoom": 17},
        {"variant": "debiased"},
        {"codec": "int8"},
        {"window_px": 768},
        {"precision": "fp32"},
    ]:
        ids.add(FeatureSchema(**{**base.model_dump(), **change}).schema_id)
    assert len(ids) == 6


@pytest.mark.parametrize(
    "bad", [{"core_px": 250}, {"window_px": 500}, {"core_px": 512, "window_px": 256}]
)
def test_schema_validation(bad: dict) -> None:
    with pytest.raises(ValueError):
        FeatureSchema(**bad)


def test_require_compatible() -> None:
    a, b = FeatureSchema(), FeatureSchema(codec="int8")
    a.require_compatible(FeatureSchema())
    with pytest.raises(SchemaMismatchError, match="codec"):
        a.require_compatible(b)


def test_block_geometry() -> None:
    assert block_of_tile(143_000, 90_900, 8) == (17_875, 11_362)
    assert block_tile_range(2, 3, 8) == (16, 23, 24, 31)


def _write_store(
    root: Path, schema: FeatureSchema, blocks: dict[tuple[int, int], np.ndarray]
) -> None:
    (root / f"z{schema.zoom}").mkdir(parents=True)
    (root / "schema.json").write_text(schema.model_dump_json())
    with (root / "blocks.jsonl").open("w") as f:
        for (bx, by), arr in blocks.items():
            np.save(root / f"z{schema.zoom}" / f"{bx}_{by}.npy", arr)
            t = schema.block_tiles
            f.write(json.dumps({"bx": bx, "by": by, "valid": [1] * (t * t)}) + "\n")


def test_store_read_patches_across_blocks(tmp_path: Path) -> None:
    s = FeatureSchema(dim=2, block_tiles=1)  # block = 1 tile = 16x16 patches
    n = s.block_patches
    assert n == 16

    def blk(v: float) -> np.ndarray:
        a = np.full((n, n, 2), v, dtype=np.float16)
        a[..., 1] = np.arange(n * n, dtype=np.float16).reshape(n, n)  # position code
        return a

    _write_store(tmp_path, s, {(5, 7): blk(1), (6, 7): blk(2), (5, 8): blk(3)})
    st = FeatureStore(tmp_path)
    assert len(st) == 3 and st.has_block(5, 7) and not st.has_block(6, 8)
    # window spanning (5,7) | (6,7) / (5,8) | (6,8 missing): patches x 5*16+14 .. 6*16+2, y 7*16+14 .. 8*16+2
    x0, y0 = 5 * n + 14, 7 * n + 14
    arr, ok = st.read_patches(x0, y0, x0 + 4, y0 + 4)
    assert arr.shape == (4, 4, 2)
    assert arr[0, 0, 0] == 1 and arr[0, 3, 0] == 2 and arr[3, 0, 0] == 3 and arr[3, 3, 0] == 0
    assert ok.tolist() == [[True, True, True, True]] * 2 + [[True, True, False, False]] * 2
    assert arr[0, 0, 1] == 14 * n + 14  # patch (14, 14) of block (5, 7)


def test_store_open_checks_schema(tmp_path: Path) -> None:
    s = FeatureSchema(dim=2, block_tiles=1)
    root = tmp_path / s.schema_id
    _write_store(root, s, {(0, 0): np.zeros((16, 16, 2), np.float16)})
    assert len(FeatureStore.open(s, root=tmp_path)) == 1
    # a store written for another codec must not be opened with this schema
    other = FeatureSchema(dim=2, block_tiles=1, codec="int8")
    (tmp_path / other.schema_id).symlink_to(root)
    with pytest.raises(SchemaMismatchError):
        FeatureStore.open(other, root=tmp_path)
