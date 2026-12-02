"""Read mosaics (arbitrary tile rectangles) from the on-disk tile store.

Tiles are the source of truth and are never re-encoded: pixel blocks are composed on demand, so
feature extraction sees exactly the pixels the WMTS service delivered. Missing tiles are zero
(black), and the number of missing tiles is returned so callers can reject incomplete blocks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from satfinder.config import TILE_SIZE
from satfinder.imagery.geo import TileRange
from satfinder.imagery.wmts import tile_path


def read_mosaic(root: Path, rng: TileRange, workers: int = 8) -> tuple[np.ndarray, int]:
    """Compose ``rng`` into an (H, W, 3) uint8 array; returns (image, n_missing_tiles)."""
    img, present = read_mosaic_with_mask(root, rng, workers)
    return img, int((~present).sum())


def read_mosaic_with_mask(
    root: Path, rng: TileRange, workers: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Like :func:`read_mosaic` but returns a ``(n_y, n_x)`` bool mask of tiles that were read.

    Files are read by a thread pool (the tile store can sit on a high-latency bind mount, where
    ``stat``/``open`` cost ~10 ms each) and missing files are detected by the failed open, so no
    separate ``exists()`` round trip is needed.
    """
    h, w = rng.shape_px
    out = np.zeros((h, w, 3), dtype=np.uint8)
    present = np.zeros((rng.n_y, rng.n_x), dtype=bool)

    def load(xy: tuple[int, int]) -> None:
        x, y = xy
        try:
            with Image.open(tile_path(root, rng.zoom, x, y)) as im:
                tile = np.asarray(im.convert("RGB"))
        except FileNotFoundError:
            return
        r, c = y - rng.y_min, x - rng.x_min
        out[r * TILE_SIZE : (r + 1) * TILE_SIZE, c * TILE_SIZE : (c + 1) * TILE_SIZE] = tile
        present[r, c] = True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(load, rng.tiles()))
    return out, present
