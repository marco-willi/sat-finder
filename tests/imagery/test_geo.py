import math

import pytest

from satfinder.config import load_region
from satfinder.imagery.geo import (
    PixelGrid,
    global_px_to_lonlat,
    gsd_m_per_px,
    latlon_to_tile,
    lonlat_to_global_px,
    resolution_m_per_px,
    tile_range,
    tile_to_latlon,
)

STEPHANSDOM = (48.2086, 16.3731)  # lat, lon


def test_stephansdom_tile_is_inside_v1_central_region() -> None:
    x, y = latlon_to_tile(*STEPHANSDOM, 18)
    n = 2**18
    assert x == int((STEPHANSDOM[1] + 180) / 360 * n)  # slippy-map formula (OSM wiki)
    assert y == int((1 - math.asinh(math.tan(math.radians(STEPHANSDOM[0]))) / math.pi) / 2 * n)
    rng = tile_range(load_region("vienna_central_v1").bbox, 18)
    assert rng.x_min <= x <= rng.x_max and rng.y_min <= y <= rng.y_max


@pytest.mark.parametrize("zoom", [10, 17, 18, 19])
def test_lonlat_global_px_roundtrip(zoom: int) -> None:
    lon, lat = 16.3731, 48.2086
    gx, gy = lonlat_to_global_px(lon, lat, zoom)
    lon2, lat2 = global_px_to_lonlat(gx, gy, zoom)
    assert lon2 == pytest.approx(lon, abs=1e-9)
    assert lat2 == pytest.approx(lat, abs=1e-9)


def test_tile_corner_roundtrip() -> None:
    lat, lon = tile_to_latlon(143_000, 90_900, 18)
    # a point just south-east of the north-west corner is inside the tile
    assert latlon_to_tile(lat - 1e-9, lon + 1e-9, 18) == (143_000, 90_900)


def test_gsd_z18_vienna_is_about_40cm() -> None:
    assert gsd_m_per_px(48.2, 18) == pytest.approx(0.3976, abs=0.005)
    assert resolution_m_per_px(18) == pytest.approx(0.5972, abs=1e-3)  # equator


def test_v1_vienna_central_is_23_by_28_tiles() -> None:
    """v1's demo image is 5888 x 7168 px = 23 x 28 WMTS tiles at z18."""
    rng = tile_range(load_region("vienna_central_v1").bbox, 18)
    assert (rng.n_x, rng.n_y) == (23, 28)
    assert rng.shape_px == (7168, 5888)
    assert rng.n_tiles == 644


def test_pilot_contains_v1_region_and_full_matches_v1_counts() -> None:
    c = tile_range(load_region("vienna_central_v1").bbox, 18)
    p = tile_range(load_region("vienna_pilot_inner").bbox, 18)
    assert p.x_min <= c.x_min and c.x_max <= p.x_max
    assert p.y_min <= c.y_min and c.y_max <= p.y_max
    full = tile_range(load_region("vienna_full").bbox, 18)
    assert full.n_tiles == 75_900  # v1 documents "~72,000 tiles"


def test_pixel_grid_roundtrip_and_affine() -> None:
    grid = PixelGrid(18, 143_000, 90_900)
    lon, lat = grid.pixel_to_lonlat(1234.5, 678.25)
    col, row = grid.lonlat_to_pixel(lon, lat)
    assert (col, row) == (pytest.approx(1234.5, abs=1e-6), pytest.approx(678.25, abs=1e-6))
    ox, dx, _, oy, _, dy = grid.affine()
    mx, my = grid.pixel_to_mercator(10, 20)
    assert mx == pytest.approx(ox + 10 * dx) and my == pytest.approx(oy + 20 * dy)
