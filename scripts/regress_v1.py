"""Regression: v2 extraction vs v1's stored embeddings on v1's own stitched image.

    uv run python scripts/regress_v1.py vienna

Modes
  v1-exact  core == window == 512, fp32  → must match v1 (cosine ≈ 1)
  bf16      same, bf16 autocast          → quantifies precision loss
  context   window 512 / core 256        → how much real context changes the features
"""

from __future__ import annotations

import sys
import time

import numpy as np
from PIL import Image

from satfinder.config import data_dir
from satfinder.features.extract import extract_grid
from satfinder.features.model import Backbone
from satfinder.features.schema import FeatureSchema

Image.MAX_IMAGE_PIXELS = None


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float32), b.astype(np.float32)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)


def border_profile(c: np.ndarray, period: int) -> tuple[float, float]:
    """Mean cosine at patches on a tile border (first/last patch of each period) vs interior."""
    pos = np.arange(c.shape[1]) % period
    edge = (pos == 0) | (pos == period - 1)
    return float(c[:, edge].mean()), float(c[:, ~edge].mean())


def main(city: str) -> None:
    img = np.asarray(Image.open(data_dir() / "v1_assets" / f"{city}.jpg").convert("RGB"))
    v1 = np.load(data_dir() / "v1_assets" / f"{city}_embeddings.npz")["features"]
    print(f"image {img.shape}, v1 features {v1.shape} {v1.dtype}")
    runs = {
        "v1-exact (fp32, core=window=512)": dict(window_px=512, core_px=512, precision="fp32"),
        "bf16 (core=window=512)": dict(window_px=512, core_px=512, precision="bf16"),
        "context (bf16, window 512, core 256)": dict(window_px=512, core_px=256, precision="bf16"),
    }
    base_feats = None
    for name, kw in runs.items():
        s = FeatureSchema(**kw)
        bb = Backbone(s)
        t0 = time.perf_counter()
        f = extract_grid(img, bb, batch_size=4)
        dt = time.perf_counter() - t0
        c = cos(f, v1)
        e, i = border_profile(c, 32)  # v1 tiles are 512 px = 32 patches
        print(
            f"{name:42s} {dt:5.1f}s  cos vs v1: mean {c.mean():.4f}  p1 {np.percentile(c, 1):.4f}  "
            f"min {c.min():.4f} | on v1-tile borders {e:.4f}, interior {i:.4f}"
        )
        if "exact" in name:
            base_feats = f
        elif base_feats is not None and "context" in name:
            cc = cos(f, base_feats)
            print(
                f"   context vs v1-exact: mean {cc.mean():.4f}, border {border_profile(cc, 32)[0]:.4f}"
            )
        del bb


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vienna")
