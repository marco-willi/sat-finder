"""Web-Mercator ("google3857") tile and pixel geometry.

Conventions (identical to v1's download scripts, so tile ranges are comparable):

* Tile (x, y) at zoom z, y grows southwards, 256 px tiles.
* A *pixel grid* is a mosaic of tiles anchored at tile (x0, y0): ``col = global_x - 256*x0``,
  ``row = global_y - 256*y0``; pixel coordinates refer to pixel *corners* (the centre of pixel
  ``(c, r)`` is ``(c + .5, r + .5)``).
* Ground sampling distance at latitude φ is ``156543.03 * cos(φ) / 2**z`` m/px.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from satfinder.config import TILE_SIZE, BBox

EARTH_RADIUS_M = 6378137.0
MERCATOR_HALF_WORLD_M = math.pi * EARTH_RADIUS_M  # 20037508.342789244


def world_size_px(zoom: int) -> int:
    """Width of the whole Web-Mercator world in pixels at ``zoom``."""
    return TILE_SIZE * 2**zoom


def resolution_m_per_px(zoom: int) -> float:
    """Metres per pixel *in Web-Mercator units* (true ground distance needs cos(lat))."""
    return 2 * MERCATOR_HALF_WORLD_M / world_size_px(zoom)


def gsd_m_per_px(lat: float, zoom: int) -> float:
    """Ground sampling distance (true metres per pixel) at latitude ``lat``."""
    return resolution_m_per_px(zoom) * math.cos(math.radians(lat))


def lonlat_to_global_px(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """WGS84 lon/lat → global pixel coordinates at ``zoom`` (origin: north-west world corner)."""
    n = world_size_px(zoom)
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def global_px_to_lonlat(x: float, y: float, zoom: int) -> tuple[float, float]:
    """Inverse of :func:`lonlat_to_global_px`."""
    n = world_size_px(zoom)
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    return lon, lat


def latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """Tile containing the point (lat first, as in v1)."""
    gx, gy = lonlat_to_global_px(lon, lat, zoom)
    return int(gx // TILE_SIZE), int(gy // TILE_SIZE)


def tile_to_latlon(x: int, y: int, zoom: int) -> tuple[float, float]:
    """North-west corner of tile (x, y) as (lat, lon)."""
    lon, lat = global_px_to_lonlat(x * TILE_SIZE, y * TILE_SIZE, zoom)
    return lat, lon


@dataclass(frozen=True)
class TileRange:
    """Inclusive rectangular range of tiles at one zoom level."""

    zoom: int
    x_min: int
    x_max: int
    y_min: int
    y_max: int

    @property
    def n_x(self) -> int:
        return self.x_max - self.x_min + 1

    @property
    def n_y(self) -> int:
        return self.y_max - self.y_min + 1

    @property
    def n_tiles(self) -> int:
        return self.n_x * self.n_y

    @property
    def shape_px(self) -> tuple[int, int]:
        """(height, width) of the mosaic of this range in pixels."""
        return self.n_y * TILE_SIZE, self.n_x * TILE_SIZE

    def tiles(self) -> list[tuple[int, int]]:
        """All (x, y) tiles, row-major (y outer, x inner)."""
        return [
            (x, y)
            for y in range(self.y_min, self.y_max + 1)
            for x in range(self.x_min, self.x_max + 1)
        ]

    def grid(self) -> PixelGrid:
        return PixelGrid(self.zoom, self.x_min, self.y_min)


def tile_range(bbox: BBox, zoom: int) -> TileRange:
    """Tiles covering ``bbox`` (same arithmetic as v1: corner tiles inclusive)."""
    x_min, y_max = latlon_to_tile(bbox.min_lat, bbox.min_lon, zoom)
    x_max, y_min = latlon_to_tile(bbox.max_lat, bbox.max_lon, zoom)
    return TileRange(zoom, x_min, x_max, y_min, y_max)


@dataclass(frozen=True)
class PixelGrid:
    """Pixel coordinates of a tile mosaic anchored at tile (x0, y0).

    Pixel ``(col, row)`` ↔ lon/lat ↔ EPSG:3857 metres; all conversions are exact inverses.
    """

    zoom: int
    x0: int
    y0: int

    def lonlat_to_pixel(self, lon: float, lat: float) -> tuple[float, float]:
        gx, gy = lonlat_to_global_px(lon, lat, self.zoom)
        return gx - TILE_SIZE * self.x0, gy - TILE_SIZE * self.y0

    def pixel_to_lonlat(self, col: float, row: float) -> tuple[float, float]:
        return global_px_to_lonlat(col + TILE_SIZE * self.x0, row + TILE_SIZE * self.y0, self.zoom)

    def pixel_to_mercator(self, col: float, row: float) -> tuple[float, float]:
        """Pixel → EPSG:3857 (x east, y north) in metres."""
        res = resolution_m_per_px(self.zoom)
        gx, gy = col + TILE_SIZE * self.x0, row + TILE_SIZE * self.y0
        return -MERCATOR_HALF_WORLD_M + gx * res, MERCATOR_HALF_WORLD_M - gy * res

    def affine(self) -> tuple[float, float, float, float, float, float]:
        """GDAL-style geotransform (x0, dx, 0, y0, 0, -dy) in EPSG:3857 metres."""
        res = resolution_m_per_px(self.zoom)
        ox, oy = self.pixel_to_mercator(0, 0)
        return ox, res, 0.0, oy, 0.0, -res
