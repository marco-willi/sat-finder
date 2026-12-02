"""Paths and region configuration.

Large data (tiles, embeddings) lives in ``SATFINDER_DATA_DIR`` (default ``<repo>/data``, which is
persistent because ``/workspace`` is bind-mounted from the host). Regions are plain YAML files in
``configs/regions`` so that exact demo boundaries are config, not code.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
REGIONS_DIR = REPO_ROOT / "configs" / "regions"

PATCH_SIZE = 16  # DINOv3 ViT-L/16 patch size in pixels
TILE_SIZE = 256  # WMTS (Web Mercator "google3857") tile size in pixels


def data_dir() -> Path:
    """Root directory for downloaded imagery and computed features."""
    return Path(os.environ.get("SATFINDER_DATA_DIR", REPO_ROOT / "data")).expanduser()


class BBox(BaseModel):
    """Geographic bounding box in WGS84 degrees."""

    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float

    @model_validator(mode="after")
    def _check_order(self) -> BBox:
        if not (self.min_lat < self.max_lat and self.min_lon < self.max_lon):
            raise ValueError(f"degenerate bbox: {self}")
        return self


class Source(BaseModel):
    """Imagery source (currently only WMTS XYZ-style tile servers)."""

    kind: str = "wmts"
    url_template: str  # with {z} {y} {x}
    layer: str = ""


class Region(BaseModel):
    """A named area at a fixed zoom: bbox + zoom + imagery source (+ attribution)."""

    name: str
    bbox: BBox
    zoom: int = Field(ge=0, le=22)
    source: Source
    attribution: str = ""

    def data_path(self) -> Path:
        """Directory holding all raw imagery for this region."""
        return data_dir() / "regions" / self.name


def check_region_layer(region: Region, imagery_layer: str) -> None:
    """Refuse to serve features over a different imagery layer (the basemap would not match)."""
    if region.source.layer != imagery_layer:
        same = sorted(
            p.stem
            for p in REGIONS_DIR.glob("*.yaml")
            if (yaml.safe_load(p.read_text()) or {}).get("source", {}).get("layer") == imagery_layer
        )
        raise ValueError(
            f"region {region.name!r} serves layer {region.source.layer!r} but the feature store "
            f"was extracted from {imagery_layer!r}; pick a matching region, e.g. {same}"
        )


def load_region(name: str) -> Region:
    """Load ``configs/regions/<name>.yaml``."""
    path = REGIONS_DIR / f"{name}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in REGIONS_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"unknown region {name!r}; known: {known}")
    return Region.model_validate(yaml.safe_load(path.read_text()))
