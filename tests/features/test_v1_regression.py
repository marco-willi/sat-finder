"""v2 extraction reproduces v1's stored embeddings (GPU + v1 assets required).

Run with:  uv run pytest -m gpu
"""

import numpy as np
import pytest

from satfinder.config import data_dir

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.slow]

ASSETS = data_dir() / "v1_assets"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not (ASSETS / "vienna_embeddings.npz").exists(), reason="v1 assets missing")
def test_v1_exact_mode_matches_v1_embeddings() -> None:
    from PIL import Image

    from satfinder.features.extract import extract_grid
    from satfinder.features.model import Backbone
    from satfinder.features.schema import FeatureSchema

    Image.MAX_IMAGE_PIXELS = None
    img = np.asarray(Image.open(ASSETS / "vienna.jpg").convert("RGB"))
    v1 = np.load(ASSETS / "vienna_embeddings.npz")["features"]  # (448, 368, 1024) float32
    # a crop aligned to v1's 512 px tile grid (so tiles are identical): 2x2 tiles from tile (3, 2)
    y0, x0 = 2 * 512, 3 * 512
    crop = img[y0 : y0 + 1024, x0 : x0 + 1024]
    ref = v1[y0 // 16 : (y0 + 1024) // 16, x0 // 16 : (x0 + 1024) // 16]

    schema = FeatureSchema(window_px=512, core_px=512, precision="fp32")  # v1-exact mode
    got = extract_grid(crop, Backbone(schema), batch_size=4).astype(np.float32)
    cos = (got * ref).sum(-1) / (np.linalg.norm(got, axis=-1) * np.linalg.norm(ref, axis=-1))
    assert cos.mean() > 0.9999 and cos.min() > 0.998
