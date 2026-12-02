"""Entry point of the demo app (local container and Hugging Face Space).

What is served comes from ``configs/deploy.yaml`` (store, region, Dataset revision, presets); see the
design ``docs/designs/publish_demo.md`` §2-3. The web server answers at once; a loader thread
downloads the deploy store from the pinned HF Dataset revision, preloads it and then serves it
(phase ``starting`` -> ``ready``). With ``default_store`` set (option 2), a small default store from
the image is served first (``default`` -> ``loading`` -> ``full``).

Environment:
  SATFINDER_DATA_DIR     root with ``features/<schema_id>/`` (default: <repo>/data)
  SATFINDER_FEATURES     override deploy.yaml ``store`` (a directory name under <data>/features)
  SATFINDER_REGION       override deploy.yaml ``region``
  SATFINDER_NO_DOWNLOAD  1 = open the store from <data>/features directly (tests, local, offline build)
  SATFINDER_DEFAULT_DIR  option 2: directory holding ``<default_store>/`` (image: /app/default)
  SATFINDER_PRELOAD      0 = do not preload (Cloud Run: the downloaded files already sit in memory)
  SATFINDER_DEPLOY       path of deploy.yaml (default: configs/deploy.yaml)
  SATFINDER_PRESETS_DIR  directory of the deploy.yaml ``presets`` files (default: configs/presets)
  PORT                   default 7860 (the Space port)
"""

from __future__ import annotations

import os

# Small matmuls (one query vs. 16k x 1024 blocks) are fastest with 1-2 BLAS threads; the default
# (all cores) oversubscribes and is ~3x slower. Must be set before numpy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import logging
from pathlib import Path

import uvicorn

from satfinder.app.api import create_app
from satfinder.app.presets import PresetRegistry
from satfinder.app.runtime import (
    Loader,
    Phase,
    StoreHolder,
    dir_bytes,
    hub_download,
    hub_total_bytes,
)
from satfinder.app.search_gate import SearchGate
from satfinder.app.variant import Variant, variant_name
from satfinder.config import REPO_ROOT, check_region_layer, data_dir, load_region
from satfinder.deploy import DEPLOY_PATH, load_deploy
from satfinder.features.codec_store import open_store

OVERLAY_MAX_K = 2  # a level-k heat tile scans 4^k blocks; k <= 2 keeps a tile at <= 16 blocks


PRELOAD = os.environ.get("SATFINDER_PRELOAD", "1") != "0"


def _open_checked(root: Path, expect: str, region) -> Variant:
    store = open_store(root)
    if store.schema.schema_id != expect:
        raise SystemExit(f"{root} holds {store.schema.schema_id}, deploy.yaml expects {expect}")
    check_region_layer(region, store.schema.imagery_layer)
    if PRELOAD:
        store.preload()
    return Variant.of(variant_name(store), store)


def _no_download(repo: str, revision: str, store: str, local_dir: Path) -> None:
    if not (local_dir / store / "schema.json").exists():
        raise FileNotFoundError(f"SATFINDER_NO_DOWNLOAD=1 but {local_dir / store} is missing")


def build_app(*, start_loader: bool = True):
    cfg = load_deploy(os.environ.get("SATFINDER_DEPLOY", DEPLOY_PATH))
    store_id = os.environ.get("SATFINDER_FEATURES") or cfg.store
    region = load_region(os.environ.get("SATFINDER_REGION") or cfg.region)
    features = data_dir() / "features"
    no_download = os.environ.get("SATFINDER_NO_DOWNLOAD") == "1"
    if not no_download and not cfg.dataset.revision:
        raise SystemExit(
            "deploy.yaml has no dataset.revision: run `make publish-store` and pin the printed "
            "sha, or set SATFINDER_NO_DOWNLOAD=1 to serve a local store"
        )
    holder = StoreHolder()
    gate = SearchGate()
    holder.exclusive = gate.exclusive  # the swap waits for the running search
    presets = PresetRegistry.load(
        Path(os.environ.get("SATFINDER_PRESETS_DIR", REPO_ROOT / "configs" / "presets")),
        cfg.presets,
    )
    loader = None
    if cfg.option2:
        default_dir = Path(os.environ.get("SATFINDER_DEFAULT_DIR", "/app/default"))
        default = _open_checked(default_dir / cfg.default_store, store_id, region)
        presets.on_ready(default)  # presets answer from the first second
        holder.set(default)
        holder.phase = Phase.DEFAULT
        holder.timings.mark("ready")
    if no_download and not cfg.option2:
        v = _open_checked(features / store_id, store_id, region)
        presets.on_ready(v)
        holder.set(v)
        holder.phase = Phase.READY
        holder.timings.mark("ready")
    else:
        # option 2 without download (local, a mounted store): the same swap, from <data>/features
        download, total_bytes = hub_download, hub_total_bytes
        if no_download:
            download = _no_download

            def total_bytes(repo: str, revision: str, store: str) -> int:
                return dir_bytes(features / store)

        loader = Loader(
            holder,
            repo=cfg.dataset.repo,
            revision=cfg.dataset.revision or "local",
            store=store_id,
            local_dir=features,
            region=region,
            preload=PRELOAD,
            on_ready=presets.on_ready,  # train the presets on the full store before the swap
            download=download,
            total_bytes=total_bytes,
        )
    app = create_app(
        holder,
        wmts_template=region.source.url_template,
        attribution=region.attribution,
        max_overlay_k=OVERLAY_MAX_K,
        gate=gate,
        presets=presets,
    )
    if loader is not None and start_loader:
        loader.start()
    return app


app = build_app() if os.environ.get("SATFINDER_EAGER", "1") == "1" else None

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # one process: the search gate, the caches and the preloaded store live in this process
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
