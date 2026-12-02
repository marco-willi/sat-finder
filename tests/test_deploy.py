"""configs/deploy.yaml is what the Space serves (design docs/designs/publish_demo.md §2)."""

import ast

import pytest

from satfinder.config import REPO_ROOT, data_dir, load_region
from satfinder.deploy import DeployConfig, load_deploy


def test_deploy_yaml_validates() -> None:
    cfg = load_deploy()
    assert cfg.store and cfg.codec in cfg.store
    assert load_region(cfg.region).source.layer
    for name in cfg.presets:
        assert (REPO_ROOT / "configs" / "presets" / f"{name}.json").exists(), name
    assert cfg.option2 == (cfg.default_store is not None)


def test_empty_presets_and_unset_revision_are_valid() -> None:
    cfg = DeployConfig.model_validate(
        {"codec": "c", "store": "s", "region": "vienna_full", "dataset": {"repo": "u/d"}}
    )
    assert cfg.presets == [] and cfg.dataset.revision is None and not cfg.option2
    with pytest.raises(ValueError):
        DeployConfig.model_validate({**cfg.model_dump(), "typo_key": 1})


def test_local_store_matches_region_layer() -> None:
    cfg = load_deploy()
    root = data_dir() / "features" / cfg.store
    if not (root / "schema.json").exists():
        pytest.skip("deploy store not present locally")
    from satfinder.features.codec_store import open_store

    store = open_store(root)
    assert store.schema.imagery_layer == load_region(cfg.region).source.layer
    if cfg.default_blocks:
        assert {tuple(b) for b in cfg.default_blocks} <= set(store.block_ids())


def test_app_runs_one_process() -> None:
    """The gate, caches and the preloaded store are per process: uvicorn gets the app object."""
    tree = ast.parse((REPO_ROOT / "app.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "uvicorn.run"]  # fmt: skip
    assert calls and isinstance(calls[0].args[0], ast.Name)
    assert not any(k.arg == "workers" for k in calls[0].keywords)
