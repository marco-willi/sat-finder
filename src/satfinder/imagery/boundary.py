"""City boundary polygon and which tiles intersect it.

Vienna's official boundary comes from the City of Vienna open-data WFS (layer
``ogdwien:LANDESGRENZEOGD``, CC BY 4.0). Tile membership is computed by rasterising the polygon on
a 4× supersampled tile grid (no shapely needed) and keeping every tile with any covered sub-pixel.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import requests

from satfinder.config import TILE_SIZE, data_dir
from satfinder.imagery.geo import TileRange, lonlat_to_global_px

VIENNA_WFS = (
    "https://data.wien.gv.at/daten/geo?service=WFS&request=GetFeature&version=1.1.0"
    "&typeName=ogdwien:LANDESGRENZEOGD&srsName=EPSG:4326&outputFormat=json"
)
SUPERSAMPLE = 4


def boundary_path(name: str = "vienna") -> Path:
    return data_dir() / "boundaries" / f"{name}.geojson"


def fetch_vienna_boundary(path: Path | None = None, *, force: bool = False) -> Path:
    """Download the Vienna boundary GeoJSON (cached)."""
    path = path or boundary_path("vienna")
    if path.exists() and not force:
        return path
    r = requests.get(VIENNA_WFS, timeout=60, headers={"User-Agent": "satfinder/0.0.1"})
    r.raise_for_status()
    json.loads(r.content)  # validate
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return path


def load_rings(path: Path) -> list[list[list[tuple[float, float]]]]:
    """Polygons as ``[polygon][ring][(lon, lat)]`` (ring 0 = exterior, others = holes)."""
    gj = json.loads(path.read_text())
    feats = gj["features"] if gj["type"] == "FeatureCollection" else [gj]
    polys: list = []
    for f in feats:
        g = f["geometry"]
        if g["type"] == "Polygon":
            polys.append([[(p[0], p[1]) for p in ring] for ring in g["coordinates"]])
        elif g["type"] == "MultiPolygon":
            for poly in g["coordinates"]:
                polys.append([[(p[0], p[1]) for p in ring] for ring in poly])
    return polys


def tile_mask(polygons: list, rng: TileRange) -> np.ndarray:
    """Boolean (n_y, n_x) array: True where the tile intersects any polygon."""
    s = SUPERSAMPLE
    big = np.zeros((rng.n_y * s, rng.n_x * s), dtype=np.uint8)

    def to_sub(ring: list[tuple[float, float]]) -> np.ndarray:
        pts = []
        for lon, lat in ring:
            gx, gy = lonlat_to_global_px(lon, lat, rng.zoom)
            pts.append(((gx / TILE_SIZE - rng.x_min) * s, (gy / TILE_SIZE - rng.y_min) * s))
        return np.round(np.asarray(pts)).astype(np.int32)

    for poly in polygons:
        layer = np.zeros_like(big)
        cv2.fillPoly(layer, [to_sub(poly[0])], 1)
        for hole in poly[1:]:
            cv2.fillPoly(layer, [to_sub(hole)], 0)
        big |= layer
    return big.reshape(rng.n_y, s, rng.n_x, s).max(axis=(1, 3)).astype(bool)


def tiles_in_polygons(polygons: list, rng: TileRange) -> list[tuple[int, int]]:
    """(x, y) tiles of ``rng`` that intersect the polygons (row-major)."""
    m = tile_mask(polygons, rng)
    ys, xs = np.nonzero(m)
    return [(int(rng.x_min + x), int(rng.y_min + y)) for y, x in zip(ys, xs, strict=True)]
