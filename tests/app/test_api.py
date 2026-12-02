import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from satfinder.app.api import create_app
from satfinder.features.schema import FeatureSchema
from satfinder.features.store import FeatureStore

D = 8
BX0, BY0 = 100, 200  # block origin (1 tile = 16 patches = 256 px per block)


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    s = FeatureSchema(dim=D, block_tiles=1)
    root = tmp_path / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    rng = np.random.default_rng(0)
    with (root / "blocks.jsonl").open("w") as f:
        for by in range(2):
            for bx in range(2):
                blk = rng.standard_normal((16, 16, D)).astype(np.float16)
                if (bx, by) == (1, 1):  # a "pool": strongly aligned with the first axis
                    blk[4:7, 4:7] = (
                        np.array([8, 0, 0, 0, 0, 0, 0, 0], np.float16) + blk[4:7, 4:7] * 0.1
                    )
                np.save(root / "z18" / f"{BX0 + bx}_{BY0 + by}.npy", blk)
                f.write(json.dumps({"bx": BX0 + bx, "by": BY0 + by, "valid": [1]}) + "\n")
    app = create_app(
        FeatureStore(root), wmts_template="http://x/{z}/{y}/{x}.jpeg", attribution="attr"
    )
    return TestClient(app)


def gpx(bx: int, by: int, px: int, py: int) -> tuple[float, float]:
    """Global pixel (patch centre) of patch (px, py) inside block (bx, by)."""
    return ((BX0 + bx) * 16 + px) * 16 + 8, ((BY0 + by) * 16 + py) * 16 + 8


def test_info_and_health(client: TestClient) -> None:
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["phase"] == "ready" and h["n_blocks"] == 4
    assert {"schema_id", "timings", "download_progress"} <= h.keys()
    d = client.get("/api/info").json()
    assert d["phase"] == "ready" and d["max_overlay_k"] == 6
    assert d["zoom"] == 18 and d["n_blocks"] == 4 and d["attribution"] == "attr"
    x0, y0, x1, y1 = d["extent_px"]
    assert (x1 - x0, y1 - y0) == (512, 512)
    west, south, east, north = d["extent_lonlat"]
    assert west < east and south < north


def test_heatmap_png_highlights_similar_patches(client: TestClient) -> None:
    gx, gy = gpx(1, 1, 5, 5)
    ex = client.get("/api/info").json()["extent_px"]
    r = client.post(
        "/api/heatmap",
        json={"points": [{"gx": gx, "gy": gy}], "x0": ex[0], "y0": ex[1], "x1": ex[2], "y1": ex[3]},
    )
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    rect = list(map(int, r.headers["X-Heat-Rect"].split(",")))
    assert rect == [ex[0], ex[1], 512, 512]
    img = np.asarray(Image.open(io.BytesIO(r.content)))
    assert img.shape == (32, 32, 4)
    assert (
        img[..., 3] == 255
    ).all()  # v1 colours: opaque, the overlay opacity is set by the viewer
    alpha = 255 - img[..., 2].astype(int)  # "heat": 0 up to the colormap midpoint, 255 at red
    # the 3x3 "pool" in block (1,1) -> patches (16+4..16+6) is the hottest region
    pool = alpha[16 + 4 : 16 + 7, 16 + 4 : 16 + 7]
    assert (
        pool.mean()
        > 3
        * np.delete(
            alpha.ravel(), np.ravel_multi_index(np.mgrid[20:23, 20:23], alpha.shape).ravel()
        ).mean()
    )


def test_heatmap_errors_and_edges(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    ex = client.get("/api/info").json()["extent_px"]
    body = {"x0": ex[0], "y0": ex[1], "x1": ex[2], "y1": ex[3]}
    assert client.post("/api/heatmap", json={"points": [], **body}).status_code == 422
    neg_only = {"points": [{"gx": ex[0] + 8, "gy": ex[1] + 8, "label": "neg"}], **body}
    assert client.post("/api/heatmap", json=neg_only).status_code == 422
    outside = {"points": [{"gx": 5.0, "gy": 5.0}], **body}
    r = client.post("/api/heatmap", json=outside)
    assert r.status_code == 422 and "extracted" in r.json()["detail"]
    gx, gy = gpx(0, 0, 1, 1)
    # the size limit applies to the view clamped to the extracted extent (32x32 patches here)
    big = {"points": [{"gx": gx, "gy": gy}], "x0": 0, "y0": 0, "x1": 10**6, "y1": 10**6}
    assert client.post("/api/heatmap", json=big).status_code == 200
    monkeypatch.setattr("satfinder.app.api.MAX_VIEW_PATCHES", 20)
    assert client.post("/api/heatmap", json=big).status_code == 413
    away = {
        "points": [{"gx": gx, "gy": gy}],
        "x0": 0,
        "y0": 0,
        "x1": 100,
        "y1": 100,
    }  # view outside the data
    r = client.post("/api/heatmap", json=away)
    assert r.status_code == 200 and np.asarray(Image.open(io.BytesIO(r.content))).shape == (1, 1, 4)


def test_topk_finds_the_pool(client: TestClient) -> None:
    gx, gy = gpx(1, 1, 5, 5)
    d = client.post("/api/topk", json={"points": [{"gx": gx, "gy": gy}], "k": 9}).json()
    assert len(d["hits"]) == 9 and d["n_blocks"] == 4
    pool = {
        ((101 * 16 + x) * 16 + 8, (201 * 16 + y) * 16 + 8) for x in range(4, 7) for y in range(4, 7)
    }
    assert {(h["gx"], h["gy"]) for h in d["hits"]} == pool  # exactly the 9 pool patches
    assert all(np.isfinite([h["lat"], h["lon"]]).all() for h in d["hits"])


def test_static_viewer_is_served(client: TestClient) -> None:
    r = client.get("/static/v2/index.html")
    assert r.status_code == 200 and "OpenSeadragon" in r.text
