"""What the demo Space serves: ``configs/deploy.yaml`` (ONLINE).

The single source of the served store, region, Dataset revision and presets. See the design
``docs/designs/publish_demo.md`` §2.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from satfinder.config import REPO_ROOT

DEPLOY_PATH = REPO_ROOT / "configs" / "deploy.yaml"


class DatasetRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: str
    revision: str | None = None  # commit sha, written after `make publish-store`


class DeployConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    codec: str  # deploy codec id (configs/codec/<id>.yaml), used by `make build-vienna`
    store: str  # schema id of the frozen deploy store
    region: str  # configs/regions/<region>.yaml: basemap URL, layer, attribution
    dataset: DatasetRef
    presets: list[str] = []  # configs/presets/<name>.json
    # option 2 (default store + one swap) is active iff default_store is set
    default_store: str | None = None
    default_blocks: list[tuple[int, int]] | None = None
    # reference codecs (not served)
    fallback_quality: str | None = None
    fallback_size: str | None = None
    raw_reference: str | None = None

    @property
    def option2(self) -> bool:
        return self.default_store is not None


def load_deploy(path: Path | str = DEPLOY_PATH) -> DeployConfig:
    return DeployConfig.model_validate(yaml.safe_load(Path(path).read_text()) or {})


def load_hf_token(env_file: Path = REPO_ROOT / ".env") -> None:
    """Set ``HF_TOKEN`` from ``.env`` when it is not in the environment (offline scripts only)."""
    if os.environ.get("HF_TOKEN") or not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        key, sep, val = line.partition("=")
        if sep and key.strip() == "HF_TOKEN":
            os.environ["HF_TOKEN"] = val.strip().strip("'\"")
