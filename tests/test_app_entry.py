"""app.py startup paths (no network): local store, refusal without config or revision."""

import importlib.util
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from store_helpers import write_store

APP_PY = Path(__file__).resolve().parents[1] / "app.py"


def load_app_module():
    """app.py by path (``tests/app/`` is a package named ``app``)."""
    spec = importlib.util.spec_from_file_location("satfinder_entry", APP_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(monkeypatch, tmp_path: Path, cfg: dict, start_loader: bool = False, **env):
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("SATFINDER_EAGER", "0")
    monkeypatch.setenv("SATFINDER_DEPLOY", str(deploy))
    monkeypatch.setenv("SATFINDER_DATA_DIR", str(tmp_path / "data"))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return load_app_module().build_app(start_loader=start_loader)


def cfg_for(store: str, revision=None) -> dict:
    return {"codec": "c", "store": store, "region": "vienna_full",
            "dataset": {"repo": "u/d", "revision": revision}}  # fmt: skip


def test_local_store_without_download_is_ready(monkeypatch, tmp_path) -> None:
    sid = write_store(tmp_path / "data" / "features")
    app = build(monkeypatch, tmp_path, cfg_for(sid), SATFINDER_NO_DOWNLOAD="1")
    h = TestClient(app).get("/api/health").json()
    assert h["phase"] == "ready" and h["schema_id"] == sid and h["n_blocks"] == 4
    assert TestClient(app).get("/api/info").json()["max_overlay_k"] == 2


def test_refuses_to_download_without_revision(monkeypatch, tmp_path) -> None:
    with pytest.raises(SystemExit, match="revision"):
        build(monkeypatch, tmp_path, cfg_for("anything"))


def test_with_revision_starts_in_starting(monkeypatch, tmp_path) -> None:
    app = build(monkeypatch, tmp_path, cfg_for("anything", revision="abc"))
    assert TestClient(app).get("/api/health").json()["phase"] == "starting"


def test_refuses_without_config(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SATFINDER_EAGER", "0")
    monkeypatch.setenv("SATFINDER_DEPLOY", str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        load_app_module().build_app(start_loader=False)


def test_option2_local_serves_the_default_store_then_swaps(monkeypatch, tmp_path) -> None:
    import time

    from make_default_store import make_default_store

    features = tmp_path / "data" / "features"
    sid = write_store(features)
    default = make_default_store(features / sid, [(100, 200)], tmp_path / "default")
    cfg = {**cfg_for(sid), "default_store": default.name, "default_blocks": [[100, 200]]}
    app = build(monkeypatch, tmp_path, cfg, start_loader=True, SATFINDER_NO_DOWNLOAD="1",
                SATFINDER_DEFAULT_DIR=str(tmp_path / "default"))  # fmt: skip
    client = TestClient(app)
    seen = [client.get("/api/health").json()]
    assert seen[0]["phase"] in ("default", "loading", "full") and seen[0]["schema_id"] == sid
    deadline = time.time() + 20
    while seen[-1]["phase"] != "full" and time.time() < deadline:
        time.sleep(0.05)
        seen.append(client.get("/api/health").json())
    assert seen[-1]["phase"] == "full" and seen[-1]["n_blocks"] == 4
    assert {h["n_blocks"] for h in seen} <= {1, 4}
