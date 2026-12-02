"""Publish one compressed feature store to the public HF Dataset the Space downloads from.

    uv run python scripts/publish_store.py [--store <schema_id>] [--repo <user/name>]

Defaults come from ``configs/deploy.yaml`` (``store``, ``dataset.repo``). The store lands under
``<schema_id>/`` in the Dataset (resumable: rerun after an interruption); the printed commit sha goes into ``deploy.yaml`` as
``dataset.revision``. Needs ``hf auth login`` (a write token). Refuses raw stores: they are 20+ GB and
never deployed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from satfinder.app.runtime import dir_bytes
from satfinder.config import data_dir
from satfinder.deploy import load_deploy, load_hf_token

MAX_BYTES = 10 * 1024**3  # a compressed all-Vienna store is ~2.8 GB; raw fp16 is ~24 GB

CARD = """---
license: other
license_name: dinov3-license
license_link: https://ai.meta.com/resources/models-and-libraries/dinov3-license
pretty_name: sat-finder v2 feature stores
tags: [remote-sensing, embeddings, dinov3, vienna]
---

# sat-finder v2 feature stores

Precomputed, compressed patch embeddings of Vienna orthophotos, served by the
[sat-finder v2](https://github.com/marco-willi/sat-finder) demo Space. One directory per store,
named by its schema id (`schema.json` describes the model, imagery layer, zoom and codec).

## Attribution

- **Imagery:** Stadt Wien, Orthofoto (data.wien.gv.at), CC BY 4.0. Layer: see each store's
  `schema.json` (`imagery_layer`).
- **Features:** computed with DINOv3 (`vit_large_patch16_dinov3.sat493m`, Meta AI), used under the
  [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
  Model: https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m
"""


def check_publishable(root: Path) -> None:
    """Refuse a raw store (no codec) or anything larger than ``MAX_BYTES``."""
    schema = json.loads((root / "schema.json").read_text())
    if not schema.get("codec") or not (root / "codec.json").exists():
        raise SystemExit(f"{root.name} has no codec: raw stores are never published")
    size = dir_bytes(root)
    if size > MAX_BYTES:
        raise SystemExit(f"{root.name} is {size / 1e9:.1f} GB > {MAX_BYTES / 1e9:.0f} GB")


def main() -> None:
    cfg = load_deploy()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--store", default=cfg.store, help="schema id under <data>/features")
    ap.add_argument("--repo", default=cfg.dataset.repo, help="HF Dataset repo id")
    a = ap.parse_args()

    root = data_dir() / "features" / a.store
    if not (root / "schema.json").exists():
        raise SystemExit(f"no store at {root}")
    check_publishable(root)

    load_hf_token()
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=a.repo,
        repo_type="dataset", commit_message="dataset card",
    )  # fmt: skip
    # huggingface_hub 2.x splits large folders into several commits and resumes on a rerun
    api.upload_folder(
        repo_id=a.repo, folder_path=root, path_in_repo=a.store, repo_type="dataset",
        commit_message=f"store {a.store}",
    )  # fmt: skip
    files = api.list_repo_files(a.repo, repo_type="dataset")
    local = {
        str(f.relative_to(root.parent))
        for f in root.rglob("*")
        if f.is_file() and ".cache" not in f.parts
    }
    missing = sorted(local - set(files))
    if missing:
        raise SystemExit(f"{len(missing)} files missing in {a.repo}, e.g. {missing[:3]}; rerun")
    sha = api.repo_info(a.repo, repo_type="dataset").sha
    print(f"uploaded {a.store} to {a.repo} ({len(local)} files)")
    print(f"revision: {sha}   <- put this into configs/deploy.yaml (dataset.revision)")


if __name__ == "__main__":
    main()
