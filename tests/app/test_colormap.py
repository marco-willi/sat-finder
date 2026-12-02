import numpy as np
import pytest

from satfinder.app.colormap import minmax, render, v1_colormap


def test_colormap_is_identical_to_v1() -> None:
    pytest.importorskip("torchvision")  # satfinder.v1 imports torch
    import base64
    import io

    from PIL import Image

    from satfinder.v1.visualization import similarity_to_heatmap_base64

    t = np.linspace(0, 1, 997, dtype=np.float32).reshape(1, -1)
    png = base64.b64decode(similarity_to_heatmap_base64(t))
    v1 = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    np.testing.assert_array_equal(v1_colormap(t), v1)


def test_render_scales_cosine_like_v1_and_hides_invalid_patches() -> None:
    s = np.array([[0.2, 0.4, np.nan], [0.6, 0.3, 0.9]], np.float32)
    ok = np.isfinite(s)
    t, lo, hi = minmax(s, ok)
    assert (lo, hi) == pytest.approx((0.2, 0.9)) and t[ok].min() == 0 and t[ok].max() == 1
    rgba, *_ = render(s, ok, probability=False)
    assert tuple(rgba[0, 0]) == (0, 0, 255, 255) and tuple(rgba[1, 2]) == (
        255,
        0,
        0,
        255,
    )  # blue .. red
    assert rgba[0, 2, 3] == 0  # not extracted: transparent
    p, lo, hi = render(np.full((1, 2), 0.5), np.ones((1, 2), bool), probability=True)
    assert (lo, hi) == (0.0, 1.0) and tuple(p[0, 0]) == tuple(v1_colormap(np.array([[0.5]]))[0, 0])
