import numpy as np
import pytest

from satfinder.config import load_region
from satfinder.imagery.boundary import (
    boundary_path,
    fetch_vienna_boundary,
    load_rings,
    tile_mask,
    tiles_in_polygons,
)
from satfinder.imagery.geo import TileRange, global_px_to_lonlat, gsd_m_per_px, tile_range


def _square_around_tiles(rng: TileRange, x0: int, x1: int, y0: int, y1: int, shrink: float = 0.0):
    """Polygon (lon/lat) covering tiles x0..x1, y0..y1 (inclusive), optionally shrunk by a fraction."""
    s = shrink
    corners = [
        (x0 + s, y0 + s),
        (x1 + 1 - s, y0 + s),
        (x1 + 1 - s, y1 + 1 - s),
        (x0 + s, y1 + 1 - s),
    ]
    ring = []
    for tx, ty in corners:
        lon, lat = global_px_to_lonlat(tx * 256, ty * 256, rng.zoom)
        ring.append((lon, lat))
    ring.append(ring[0])
    return [[ring]]


def test_tile_mask_square() -> None:
    rng = TileRange(18, 100, 109, 200, 209)
    # shrink slightly: a polygon exactly on a tile edge conservatively includes the neighbour
    m = tile_mask(_square_around_tiles(rng, 102, 105, 203, 206, shrink=0.2), rng)
    assert m.sum() == 16
    assert m[3:7, 2:6].all() and not m[:3].any() and not m[:, 6:].any()


def test_tile_mask_includes_partially_covered_tiles_but_not_neighbours() -> None:
    rng = TileRange(18, 100, 109, 200, 209)
    poly = _square_around_tiles(rng, 102, 102, 203, 203, shrink=0.4)  # covers only the middle 20%
    m = tile_mask(poly, rng)
    assert m.sum() == 1 and m[3, 2]


def test_tile_mask_hole() -> None:
    rng = TileRange(18, 100, 109, 200, 209)
    outer = _square_around_tiles(rng, 101, 107, 201, 207, shrink=0.2)[0][0]
    hole = _square_around_tiles(rng, 103, 105, 203, 205, shrink=-0.0)[0][0]
    m = tile_mask([[outer, hole]], rng)
    assert m.sum() == 49 - 9 and not m[3:6, 3:6].any()


@pytest.mark.network
def test_vienna_boundary_area_and_tile_count() -> None:
    path = fetch_vienna_boundary()
    polys = load_rings(path)
    assert len(polys) >= 1
    rng = tile_range(load_region("vienna_full").bbox, 18)
    tiles = tiles_in_polygons(polys, rng)
    # official area 414.87 km²; tile area at z18 ≈ (256 * gsd)²
    tile_km2 = (256 * gsd_m_per_px(48.21, 18)) ** 2 / 1e6
    assert 0.9 * 414.87 < len(tiles) * tile_km2 < 1.25 * 414.87  # border tiles inflate a bit
    assert len(tiles) < 0.65 * rng.n_tiles  # clearly fewer than the v1 bbox
    assert boundary_path().exists()
    assert isinstance(np.zeros(1), np.ndarray)
