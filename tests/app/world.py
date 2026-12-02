"""Synthetic world shared by the app tests: background noise + 3x3-patch objects of three kinds."""

import json
from pathlib import Path

import numpy as np

from satfinder.features.schema import FeatureSchema
from satfinder.features.store import FeatureStore

D = 32
P = 16
N = 8  # 8 x 8 blocks of 1 tile = 128 x 128 patches


def unit(*pairs: tuple[int, float]) -> np.ndarray:
    v = np.zeros(D, np.float32)
    for i, c in pairs:
        v[i] = c
    return v / np.linalg.norm(v)


A, B, C = 0, 1, 2
PROTOS = {
    "easy": unit((A, 1.0)),  # cos to the seed 1.0
    "water": unit((A, 0.8), (B, 0.6)),  # cos 0.8: a confuser that outranks hard pools initially
    "hard": unit((A, 0.7), (C, 0.714)),  # cos 0.7: true positives that are hard to find
}
TRUE = {"easy", "hard"}


def build_world(
    tmp_path: Path,
) -> tuple[FeatureStore, list[tuple[str, tuple[float, float, float, float]]]]:
    """Background noise (orthogonal-ish to A, B, C) + 3x3-patch objects on a grid (some across block borders)."""
    rng = np.random.default_rng(0)
    bg = rng.standard_normal((N * 16, N * 16, D)).astype(np.float32)
    bg[..., [A, B, C]] = 0
    bg /= np.linalg.norm(bg, axis=-1, keepdims=True)
    full = bg.copy()
    objects = []
    kinds = ["easy", "water", "hard"]
    i = 0
    for gy in range(5, 120, 20):
        for gx in range(5, 120, 20):
            kind = kinds[i % 3]
            i += 1
            vec = PROTOS[kind]
            noise = rng.standard_normal((3, 3, D)).astype(np.float32) * 0.04
            full[gy : gy + 3, gx : gx + 3] = vec + noise
            objects.append((kind, (gx * P, gy * P, (gx + 3) * P, (gy + 3) * P)))
    full *= 5.8  # realistic feature norm
    s = FeatureSchema(dim=D, block_tiles=1)
    root = tmp_path / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    with (root / "blocks.jsonl").open("w") as f:
        for by in range(N):
            for bx in range(N):
                np.save(
                    root / "z18" / f"{bx}_{by}.npy",
                    full[by * 16 : (by + 1) * 16, bx * 16 : (bx + 1) * 16].astype(np.float16),
                )
                f.write(json.dumps({"bx": bx, "by": by, "valid": [1]}) + "\n")
    return FeatureStore(root), objects
