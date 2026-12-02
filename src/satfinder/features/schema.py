"""Feature schema and block geometry.

A *schema* fully describes how a set of embeddings was produced, so embeddings from different
models / zooms / windows / codecs can never be mixed by accident (``FeatureStore`` refuses to).

Geometry: the global patch grid is the global pixel grid divided by the patch size. Because WMTS
tiles are 256 px and the patch size is 16, a tile is exactly 16×16 patches and patch indices are
well defined for the whole world: ``patch = global_px // 16``. Storage is split into square
*blocks* of ``block_tiles × block_tiles`` tiles aligned on the global tile grid, so blocks are
shared by all regions (demo region ⊂ pilot ⊂ all Vienna).
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from satfinder.config import PATCH_SIZE, TILE_SIZE

MODEL_SAT = "vit_large_patch16_dinov3.sat493m"
PATCHES_PER_TILE = TILE_SIZE // PATCH_SIZE  # 16


class SchemaMismatchError(ValueError):
    """Raised when embeddings with incompatible schemas are combined."""


class FeatureSchema(BaseModel):
    """Everything that determines the numerical content of the stored embeddings."""

    model_name: str = MODEL_SAT
    imagery_layer: str = "lb2024"
    zoom: int = 18
    patch_size: int = PATCH_SIZE
    dim: int = 1024
    dtype: Literal["float16", "int8", "uint8", "float32"] = "float16"
    variant: str = "original"  # extraction variant: original | debiased | stride8 ...
    codec: str = "fp16"  # representation: fp16 | int8 | pca256_int8 | tq4 ...
    reference_of: str | None = None  # schema_id of the raw store this one was derived from
    window_px: int = 512  # model input size
    core_px: int = 256  # pixels per window whose features are kept (rest = context)
    block_tiles: int = 8  # block edge in tiles
    mean: tuple[float, float, float] = (0.430, 0.411, 0.296)  # sat493m normalisation
    std: tuple[float, float, float] = (0.213, 0.156, 0.143)
    norm: Literal["final"] = "final"  # last-layer features after the final LayerNorm
    precision: str = "bf16"  # autocast precision used for extraction
    stride_px: int = Field(default=PATCH_SIZE, description="patch stride; 16 = no overlap")

    @model_validator(mode="after")
    def _check(self) -> FeatureSchema:
        if self.core_px % self.patch_size or self.window_px % self.patch_size:
            raise ValueError("window/core must be multiples of the patch size")
        if (self.window_px - self.core_px) % (2 * self.patch_size):
            raise ValueError("(window - core) must be a multiple of 2 * patch_size")
        if self.core_px > self.window_px:
            raise ValueError("core larger than window")
        if (self.block_tiles * TILE_SIZE) % self.core_px:
            raise ValueError("a block must be a whole number of core windows")
        return self

    # --- derived geometry -------------------------------------------------------------------
    @property
    def block_px(self) -> int:
        return self.block_tiles * TILE_SIZE

    @property
    def block_patches(self) -> int:
        """Edge of a block in patches (e.g. 128 for 8 tiles × 16 patches)."""
        return self.block_px // self.patch_size

    @property
    def margin_px(self) -> int:
        """Context pixels around the core of each window."""
        return (self.window_px - self.core_px) // 2

    # --- identity ---------------------------------------------------------------------------
    @property
    def schema_id(self) -> str:
        """Short, filesystem-safe id; the hash covers every field."""
        h = hashlib.sha1(
            json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        ).hexdigest()[:8]
        short = self.model_name.replace("vit_", "").split(".")[0]
        return (
            f"{self.variant}_{short}_z{self.zoom}_w{self.window_px}c{self.core_px}_{self.codec}_{h}"
        )

    def compatible_with(self, other: FeatureSchema) -> bool:
        return self.model_dump() == other.model_dump()

    def require_compatible(self, other: FeatureSchema) -> None:
        if not self.compatible_with(other):
            diff = {
                k: (v, other.model_dump()[k])
                for k, v in self.model_dump().items()
                if other.model_dump()[k] != v
            }
            raise SchemaMismatchError(f"incompatible feature schemas: {diff}")


def global_patch_of_px(gx: float, gy: float, patch_size: int = PATCH_SIZE) -> tuple[int, int]:
    """Global pixel → global patch index (floor)."""
    return int(gx // patch_size), int(gy // patch_size)


def block_of_tile(x: int, y: int, block_tiles: int) -> tuple[int, int]:
    """Block index containing tile (x, y)."""
    return x // block_tiles, y // block_tiles


def block_tile_range(bx: int, by: int, block_tiles: int) -> tuple[int, int, int, int]:
    """(x_min, x_max, y_min, y_max) tiles of block (bx, by), inclusive."""
    return (
        bx * block_tiles,
        (bx + 1) * block_tiles - 1,
        by * block_tiles,
        (by + 1) * block_tiles - 1,
    )
