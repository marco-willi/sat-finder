"""Store holder, load phases and the background loader (design docs/designs/publish_demo.md §3)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from satfinder.app.api import create_app
from satfinder.app.runtime import Loader, Phase, StoreHolder
from satfinder.config import load_region
from satfinder.features.store import FeatureStore
from store_helpers import BX0, BY0, D, write_store


@pytest.fixture()
def dataset(tmp_path: Path) -> tuple[Path, str]:
    src = tmp_path / "dataset"
    return src, write_store(src)


def fake_download(src: Path, fail: int = 0):
    calls = {"n": 0}

    def download(repo: str, revision: str, store: str, local_dir: Path) -> None:
        calls["n"] += 1
        if calls["n"] <= fail:
            raise ConnectionError("hub down")
        shutil.copytree(src / store, Path(local_dir) / store, dirs_exist_ok=True)

    download.calls = calls  # type: ignore[attr-defined]
    return download


def loader(holder, dataset, tmp_path, *, download, store=None, region="vienna_full", **kw):
    src, sid = dataset
    return Loader(
        holder, repo="u/d", revision="abc", store=store or sid, local_dir=tmp_path / "features",
        region=load_region(region), download=download,
        total_bytes=lambda *a: sum(f.stat().st_size for f in (src / sid).rglob("*") if f.is_file()),
        backoff=(0.0,), progress_every=0.01, **kw,
    )  # fmt: skip


def test_option1_starting_then_ready(dataset, tmp_path) -> None:
    holder = StoreHolder()
    client = TestClient(create_app(holder, wmts_template="x"))
    assert holder.phase == Phase.STARTING
    for path in ("/api/discover", "/api/topk", "/api/heat/query", "/api/compare"):
        r = client.post(path, json={"annotations": []})
        assert r.status_code == 503 and r.json() == {"phase": "starting"}, path
    assert client.get("/api/heat/x/0/0/0.png").status_code == 503
    info = client.get("/api/info").json()
    assert info["phase"] == "starting" and "n_blocks" not in info and "wmts_template" in info
    assert client.get("/api/health").json()["n_blocks"] == 0

    seen: list = []
    ld = loader(holder, dataset, tmp_path, download=fake_download(dataset[0]), on_ready=seen.append)
    ld.run()  # synchronously
    assert ld.error is None and holder.phase == Phase.READY
    assert len(seen) == 1 and seen[0].store.schema.schema_id == dataset[1]
    h = client.get("/api/health").json()
    assert h["phase"] == "ready" and h["n_blocks"] == 4 and h["schema_id"] == dataset[1]
    done, total = h["download_progress"]
    assert done == total > 0
    assert h["timings"]["ready"] is not None and h["timings"]["preload_s"] is not None
    assert client.get("/api/info").json()["n_blocks"] == 4


def test_download_retries_then_degrades(dataset, tmp_path) -> None:
    holder = StoreHolder()
    dl = fake_download(dataset[0], fail=2)
    loader(holder, dataset, tmp_path, download=dl).run()
    assert holder.phase == Phase.READY and dl.calls["n"] == 3  # 2 failures, third attempt works

    holder = StoreHolder()
    dl = fake_download(dataset[0], fail=3)
    ld = loader(holder, dataset, tmp_path / "b", download=dl)
    ld.run()
    assert holder.phase == Phase.DEGRADED and dl.calls["n"] == 3 and holder.current() is None


def test_schema_and_layer_mismatch_degrade(dataset, tmp_path) -> None:
    # the Dataset path holds a store whose schema id is not the one deploy.yaml names
    holder = StoreHolder()
    ld = loader(holder, dataset, tmp_path, download=fake_download(dataset[0]), store="wrong_id")
    ld._download = lambda repo, rev, store, d: shutil.copytree(
        dataset[0] / dataset[1], Path(d) / store, dirs_exist_ok=True
    )
    ld.run()
    assert holder.phase == Phase.DEGRADED and "expects wrong_id" in str(ld.error)

    holder = StoreHolder()
    ld3 = loader(holder, dataset, tmp_path / "d", download=fake_download(dataset[0]),
                 region="graz_central")  # fmt: skip
    ld3.run()
    assert holder.phase == Phase.DEGRADED and "layer" in str(ld3.error)


def test_option2_swap_keeps_running_requests_on_their_store(dataset, tmp_path) -> None:
    from satfinder.app.variant import Variant, variant_name

    small_root = tmp_path / "default"
    sid = write_store(small_root, n_blocks=1)
    small = FeatureStore(small_root / sid)
    holder = StoreHolder(
        {variant_name(small): Variant.of(variant_name(small), small)}, Phase.DEFAULT
    )
    client = TestClient(create_app(holder, wmts_template="x"))
    assert client.get("/api/info").json()["n_blocks"] == 1
    before = holder.current()  # a request that started before the swap keeps this variant
    loader(holder, dataset, tmp_path, download=fake_download(dataset[0])).run()
    assert holder.phase == Phase.FULL
    assert len(before.store) == 1 and len(holder.current().store) == 4
    assert client.get("/api/info").json()["n_blocks"] == 4


def test_heat_query_after_swap_scores_the_new_store(dataset, tmp_path) -> None:
    from satfinder.app.heat_tiles import HeatTiles
    from satfinder.retrieval.prototypes import CosineScorer

    small_root = tmp_path / "default"
    sid = write_store(small_root, n_blocks=1)
    small, full = FeatureStore(small_root / sid), FeatureStore(dataset[0] / dataset[1])
    assert small.schema.schema_id == full.schema.schema_id
    tiles = HeatTiles()
    scorer = CosineScorer(np.ones(D, np.float32) / np.sqrt(D))
    q1 = tiles.register(small, scorer, False, ["same labels"])
    q2 = tiles.register(full, scorer, False, ["same labels"])
    assert q1.id != q2.id and q2.store is full


def test_fixed_holder_keeps_variants_and_404(tmp_path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    sa, sb = write_store(a), write_store(b, n_blocks=2)
    holder = StoreHolder.fixed({"a": FeatureStore(a / sa), "b": FeatureStore(b / sb)})
    assert holder.phase == Phase.READY and list(holder.variants()) == ["a", "b"]
    assert holder.current().name == "a" and holder.current("b").name == "b"
    with pytest.raises(KeyError):
        holder.current("zzz")


def test_overlay_level_cap(dataset, tmp_path) -> None:
    store = FeatureStore(dataset[0] / dataset[1])
    client = TestClient(create_app(store, wmts_template="x", max_overlay_k=2))
    gx, gy = (BX0 * 16 + 5) * 16 + 8, (BY0 * 16 + 5) * 16 + 8
    q = client.post("/api/heat/query", json={"points": [{"gx": gx, "gy": gy}]}).json()
    assert q["max_k"] == 2
    assert client.get(f"/api/heat/{q['id']}/2/{BX0 >> 2}/{BY0 >> 2}.png").status_code == 200
    assert client.get(f"/api/heat/{q['id']}/3/0/0.png").status_code == 404
    assert client.get(f"/api/heat/{q['id']}/9/0/0.png").status_code == 400
