"""Serve the v2 app (FastAPI + OpenSeadragon viewer) on a feature store.

    uv run python scripts/serve.py [--region <region>] [--features <schema_id> ...] [--port 7860]

``--features`` and ``--region`` default to ``store`` and ``region`` in ``configs/deploy.yaml``.

Several ``--features`` (same geometry) are served as variants; the viewer gets a selector to switch
between them on the same labels, e.g. with and without positional debiasing.
Open http://localhost:7860/static/v2/index.html
"""

from __future__ import annotations

import os

# Small matmuls (one query vs. 16k x 1024 blocks) are fastest with 1-2 BLAS threads; the default
# (all cores) oversubscribes and is ~3x slower. Must be set before numpy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
from pathlib import Path

import uvicorn

from satfinder.annotations.db import SqliteAnnotationStore
from satfinder.app.api import create_app, variant_name
from satfinder.app.presets import PresetRegistry
from satfinder.app.runtime import StoreHolder
from satfinder.config import REPO_ROOT, check_region_layer, data_dir, load_region
from satfinder.deploy import load_deploy
from satfinder.features.codec_store import open_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", help="source of WMTS URL + attribution (default: deploy.yaml)")
    ap.add_argument(
        "--features",
        nargs="+",
        help="schema_id directory name(s) under <data>/features (default: deploy.yaml store); several = variants",
    )
    ap.add_argument(
        "--sessions",
        help="SQLite file for server-side sessions (default: <data>/sessions.db; 'none' disables)",
    )
    ap.add_argument(
        "--preload", action="store_true", help="load all blocks into RAM (fast queries if they fit)"
    )
    ap.add_argument(
        "--presets",
        nargs="*",
        help="preset names under configs/presets (default: deploy.yaml presets; none: --presets)",
    )
    ap.add_argument("--presets-dir", type=Path, default=REPO_ROOT / "configs" / "presets")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    cfg = load_deploy()
    base = data_dir() / "features"
    roots = [base / f for f in (a.features or [cfg.store])]
    stores = {}
    for root in roots:
        store = open_store(Path(root))
        stores[variant_name(store)] = store
        print(f"store {root.name}: {len(store)} blocks, zoom {store.schema.zoom}")
        if a.preload:
            print(f"  preloaded {store.preload() / 1e9:.2f} GB into RAM")
    region = load_region(a.region or cfg.region)
    for store in stores.values():
        check_region_layer(region, store.schema.imagery_layer)
    sessions = None
    if a.sessions != "none":
        sessions = SqliteAnnotationStore(a.sessions or data_dir() / "sessions.db")
    names = cfg.presets if a.presets is None else a.presets
    presets = PresetRegistry.load(a.presets_dir, names)
    app = create_app(
        StoreHolder.fixed(stores),
        wmts_template=region.source.url_template,
        attribution=region.attribution,
        sessions=sessions,
        presets=presets,  # trained on every variant at startup
    )
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
