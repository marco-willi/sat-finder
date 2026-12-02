"""Cached heatmap tiles: tile scores equal direct window scoring, coarse levels max-pool, ids are stable."""

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from satfinder.app.api import create_app
from satfinder.app.colormap import v1_colormap
from satfinder.features.aggregate import vector_for
from satfinder.retrieval.prototypes import PrototypeRetriever, build_query

from .world import build_world


@pytest.fixture()
def env(tmp_path: Path):
    store, objects = build_world(tmp_path / "feats")
    return TestClient(create_app(store, wmts_template="x")), store, objects


def png(r) -> np.ndarray:
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))


def test_tiles_equal_window_scores_and_pool_when_zoomed_out(env) -> None:
    client, store, objects = env
    box = next(b for k, b in objects if k == "easy")
    body = {"annotations": [{"box": list(box), "label": "pos"}]}
    q = client.post("/api/heat/query", json=body).json()
    assert q["retriever"] == "prototype" and not q["probability"] and q["tile_patches"] == store.n
    assert client.post("/api/heat/query", json=body).json()["id"] == q["id"]  # same labels, same id
    lo, hi = q["score_range"]
    n, (bx, by) = store.n, store.block_ids()[5]
    r = client.get(f"/api/heat/{q['id']}/0/{bx}/{by}.png")
    assert "immutable" in r.headers["cache-control"]
    tile = png(r)
    # the same cosine map, computed directly
    qv = build_query([vector_for(tuple(box), None, store, 160)], [], 0.5)
    s, ok = PrototypeRetriever(store).score_window(qv, bx * n, by * n, (bx + 1) * n, (by + 1) * n)
    t = np.clip((np.nan_to_num(s) - lo) / (hi - lo), 0, 1).astype(np.float32)
    want = v1_colormap(t)
    want[..., 3] = np.where(ok, 255, 0)
    np.testing.assert_allclose(tile.astype(int), want.astype(int), atol=1)
    # level 1 = 2x2 blocks max-pooled: the hottest pixel equals the hottest of its 4 children
    k1 = png(client.get(f"/api/heat/{q['id']}/1/{bx // 2}/{by // 2}.png"))
    kids = [png(client.get(f"/api/heat/{q['id']}/0/{2 * (bx // 2) + i}/{2 * (by // 2) + j}.png")) for j in (0, 1) for i in (0, 1)]  # fmt: skip
    assert k1.shape == (n, n, 4)
    assert k1[..., 0].max() == max(int(c[..., 0].max()) for c in kids)


def test_tiles_outside_the_data_errors_and_classifier(env) -> None:
    client, store, objects = env
    box = next(b for k, b in objects if k == "easy")
    q = client.post(
        "/api/heat/query", json={"annotations": [{"box": list(box), "label": "pos"}]}
    ).json()
    far = png(client.get(f"/api/heat/{q['id']}/0/9999/9999.png"))
    assert far.shape == (1, 1, 4) and far[0, 0, 3] == 0  # nothing stored there: transparent
    assert client.get("/api/heat/nope/0/0/0.png").status_code == 404
    assert client.get(f"/api/heat/{q['id']}/99/0/0.png").status_code == 400
    assert client.post("/api/heat/query", json={"annotations": []}).status_code == 422
    # 2 pos + 2 neg with 'auto' -> classifier probabilities, fixed range 0..1
    easy = [b for k, b in objects if k == "easy"][:2]
    water = [b for k, b in objects if k == "water"][:2]
    anns = [{"box": list(b), "label": "pos"} for b in easy] + [
        {"box": list(b), "label": "neg"} for b in water
    ]
    d = client.post(
        "/api/heat/query", json={"annotations": anns, "params": {"retriever": "auto"}}
    ).json()
    assert d["retriever"] == "logistic" and d["probability"] and d["score_range"] == [0.0, 1.0]
    bx, by = store.block_ids()[0]
    assert png(client.get(f"/api/heat/{d['id']}/0/{bx}/{by}.png")).shape == (store.n, store.n, 4)
