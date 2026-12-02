"""Windowing / placement logic of extraction, tested with stub backbones (no model, no GPU)."""

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from satfinder.features.extract import extract_block, extract_grid
from satfinder.features.schema import FeatureSchema
from satfinder.imagery.wmts import tile_path


class PatchMeanBackbone:
    """Feature of a patch = its mean RGB (depends on the patch only, not on context)."""

    def __init__(self, schema: FeatureSchema) -> None:
        self.schema = schema

    def preprocess(self, x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x.astype(np.float32))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, _ = x.shape
        p = self.schema.patch_size
        return x.reshape(b, h // p, p, w // p, p, 3).mean(dim=(2, 4))


class WindowMeanBackbone(PatchMeanBackbone):
    """Feature of every patch = mean over the whole window (reveals which window was used)."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, _ = x.shape
        p = self.schema.patch_size
        m = x.mean(dim=(1, 2))[:, None, None, :]
        return m.expand(b, h // p, w // p, 3).contiguous()


def _patch_means(img: np.ndarray, p: int = 16) -> np.ndarray:
    h, w = img.shape[0] // p * p, img.shape[1] // p * p
    return img[:h, :w].reshape(h // p, p, w // p, p, 3).mean(axis=(1, 3))


@pytest.mark.parametrize(("window", "core"), [(512, 256), (512, 512), (768, 256), (256, 256)])
def test_extract_grid_places_every_patch_correctly(window: int, core: int) -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(700, 1010, 3), dtype=np.uint8)  # not a multiple of core/patch
    s = FeatureSchema(dim=3, window_px=window, core_px=core)
    out = extract_grid(img, PatchMeanBackbone(s), batch_size=3)
    assert out.shape == (700 // 16, 1010 // 16, 3) and out.dtype == np.float16
    np.testing.assert_allclose(
        out.astype(np.float32), _patch_means(img), atol=0.15
    )  # fp16 rounding


def test_window_is_centred_on_core_with_real_context() -> None:
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, size=(1024, 1024, 3), dtype=np.uint8)
    s = FeatureSchema(dim=3, window_px=512, core_px=256)
    out = extract_grid(img, WindowMeanBackbone(s), batch_size=4).astype(np.float32)
    padded = np.pad(img, ((128, 128), (128, 128), (0, 0)))
    for r, c in [(0, 0), (1, 2), (3, 3)]:
        win = padded[r * 256 : r * 256 + 512, c * 256 : c * 256 + 512]
        np.testing.assert_allclose(out[r * 16, c * 16], win.mean(axis=(0, 1)), atol=0.1)


def test_compute_mask_only_runs_selected_cores() -> None:
    img = np.full((512, 512, 3), 100, dtype=np.uint8)
    s = FeatureSchema(dim=3)
    mask = np.array([[True, False], [False, False]])
    out = extract_grid(img, PatchMeanBackbone(s), compute=mask)
    assert out[:16, :16].min() == 100 and out[16:].max() == 0 and out[:, 16:].max() == 0


def _jpeg(v: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (v, v, v)).save(buf, "JPEG", quality=100)
    return buf.getvalue()


def test_extract_block_uses_neighbour_context_and_flags_missing_tiles(tmp_path: Path) -> None:
    s = FeatureSchema(dim=3, block_tiles=2, zoom=18)  # block = 2x2 tiles at tiles (10..11, 20..21)
    tiles = tmp_path / "tiles"
    # block tiles + a ring of neighbours; the tile (11, 21) of the block is missing
    for x in range(9, 13):
        for y in range(19, 23):
            if (x, y) == (11, 21):
                continue
            p = tile_path(tiles, 18, x, y)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(_jpeg(10 * (x - 9) + 40 * (y - 19)))
    feats = tmp_path / "feats"
    rec = extract_block(WindowMeanBackbone(s), 5, 10, tiles, root=feats)
    assert rec is not None and rec["n_valid_tiles"] == 3
    block = np.load(feats / s.schema_id / "z18" / "5_10.npy")
    assert block.shape == (32, 32, 3) and block.dtype == np.float16
    # tile (10, 20) = block-local (0, 0): its window covers 128 px of each neighbour
    assert block[0, 0, 0] > 0 and block[16:, 16:].max() == 0  # missing tile (11, 21) stays zero
    # context: the window of tile (10,20) mixes its own value 10+40=50 with neighbours -> not constant 50
    assert abs(float(block[0, 0, 0]) - 50.0) > 1.0
    # no tile of the block on disk -> None
    assert extract_block(WindowMeanBackbone(s), 99, 99, tiles, root=feats) is None


def test_extract_blocks_resume_and_recompute_when_neighbours_arrive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from satfinder.features.extract import extract_blocks
    from satfinder.features.store import FeatureStore

    monkeypatch.setenv("SATFINDER_DATA_DIR", str(tmp_path))
    s = FeatureSchema(dim=3, block_tiles=2)
    tiles = tmp_path / "tiles" / s.imagery_layer
    bb = PatchMeanBackbone(s)

    def put(x: int, y: int) -> None:
        p = tile_path(tiles, 18, x, y)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_jpeg(100))

    for x in (10, 11):  # block (5, 10) = tiles x 10..11, y 20..21; no neighbours yet
        for y in (20, 21):
            put(x, y)
    logs: list[str] = []
    assert extract_blocks(bb, [(5, 10)], log=logs.append) == 1
    assert extract_blocks(bb, [(5, 10)], log=logs.append) == 0  # nothing changed -> skipped
    put(12, 20)  # a neighbour inside the context ring arrives -> must recompute
    assert extract_blocks(bb, [(5, 10)], log=logs.append) == 1
    store = FeatureStore.open(s, root=tmp_path / "features")
    assert len(store) == 1 and store.valid_tiles(5, 10).all()
