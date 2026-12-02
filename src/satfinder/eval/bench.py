"""Shared plumbing of the compression benchmark scripts (OFFLINE)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from satfinder.config import data_dir
from satfinder.eval.datasets import EvalSet, default_eval_path
from satfinder.eval.harness import Harness
from satfinder.features.codec_store import open_store
from satfinder.features.compress import compress_store
from satfinder.features.store import FeatureStore

RAW_ID = "fp16_1024"
DEFAULT_VARIANTS = [
    "fp16_1024",
    "int8_1024",
    "int8v_1024",
    "pca512_int8",
    "pca256_int8",
    "pca128_int8",
    "pca256_fp16",
    "tq4_1024",
    "tq3_1024",
    "tq2_1024",
    "pca256_tq4",
    "center1024_fp16",  # diagnostic: centred raw (no reduction)
    "pca256u_fp16",  # diagnostic: PCA without centring
]
RESULTS = data_dir() / "eval" / "results"


def raw_store_dir() -> Path:
    base = data_dir() / "features"
    dirs = [
        d
        for d in base.iterdir()
        if (d / "schema.json").exists() and not (d / "codec.json").exists()
    ]
    return max(dirs, key=lambda d: (d / "blocks.jsonl").stat().st_mtime)


def blocks_outside_test(raw: FeatureStore, es: EvalSet) -> list[tuple[int, int]]:
    """Blocks that do not overlap the evaluation test area (the only ones a codec may be fitted on)."""
    ys, xs = np.nonzero(es.test)
    n = raw.n
    bad = {
        ((es.grid.px0 + x) // n, (es.grid.py0 + y) // n)
        for y, x in zip(ys[:: max(1, n // 4)], xs[:: max(1, n // 4)], strict=True)
    }
    bad |= {
        ((es.grid.px0 + x) // n, (es.grid.py0 + y) // n)
        for y, x in zip(ys, xs, strict=True)
        if x % n in (0, n - 1) or y % n in (0, n - 1)
    }
    return [b for b in raw.block_ids() if b not in bad]


def grid_blocks(raw: FeatureStore, es: EvalSet) -> list[tuple[int, int]]:
    """Blocks overlapping the evaluation grid (the only ones the benchmark reads)."""
    g, n = es.grid, raw.n
    return [
        b
        for b in raw.block_ids()
        if g.px0 <= (b[0] + 1) * n - 1
        and b[0] * n < g.px0 + g.w
        and g.py0 <= (b[1] + 1) * n - 1
        and b[1] * n < g.py0 + g.h
    ]


def find_variant_dir(raw: FeatureStore, codec_id: str) -> Path | None:
    base = data_dir() / "features"
    for d in base.iterdir():
        if (d / "codec.json").exists() and json.loads((d / "codec.json").read_text())[
            "id"
        ] == codec_id:
            sch = json.loads((d / "schema.json").read_text())
            if sch.get("reference_of") == raw.schema.schema_id:
                return d
    return None


def load_variants(
    ids: list[str], es: EvalSet, *, build: bool = True, log=print
) -> tuple[FeatureStore, dict[str, FeatureStore]]:
    raw = open_store(raw_store_dir())
    out: dict[str, FeatureStore] = {}
    fit_blocks = None
    for vid in ids:
        if vid == RAW_ID:
            out[vid] = raw
            continue
        d = find_variant_dir(raw, vid)
        if d is None:
            if not build:
                raise FileNotFoundError(
                    f"variant {vid} not built; run scripts/compress_store.py {vid} --exclude-eval pilot"
                )
            fit_blocks = fit_blocks or blocks_outside_test(raw, es)
            d = compress_store(
                raw, vid, fit_blocks=fit_blocks, only_blocks=grid_blocks(raw, es), log=log
            )
        out[vid] = open_store(d)
    return raw, out


def make_harness(ids: list[str], eval_name: str = "pilot", **kw) -> Harness:
    es = EvalSet.load(default_eval_path(eval_name))
    raw, variants = load_variants(ids, es, **kw)
    outside = set(blocks_outside_test(raw, es))
    bg = [b for b in grid_blocks(raw, es) if b in outside]  # train side of the eval grid
    return Harness(es, raw, variants, bg_blocks=bg)


def save_results(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, default=float))
    return path


def mean_sd(values: list[float]) -> dict[str, float]:
    a = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if len(a) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
    }
