"""Tiny on-disk feature stores for runtime / deploy tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from satfinder.features.schema import FeatureSchema

D = 8
BX0, BY0 = 100, 200


def write_store(root_parent: Path, n_blocks: int = 4, layer: str = "lb2024") -> str:
    """A tiny raw store (1 tile per block) under ``root_parent/<schema_id>``; returns its id."""
    s = FeatureSchema(dim=D, block_tiles=1, imagery_layer=layer)
    root = root_parent / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    rng = np.random.default_rng(0)
    with (root / "blocks.jsonl").open("w") as f:
        for i in range(n_blocks):
            bx, by = BX0 + i % 2, BY0 + i // 2
            np.save(root / "z18" / f"{bx}_{by}.npy", rng.standard_normal((16, 16, D)).astype(np.float16))  # fmt: skip
            f.write(json.dumps({"bx": bx, "by": by, "valid": [1]}) + "\n")
    return s.schema_id
