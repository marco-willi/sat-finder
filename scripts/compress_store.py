"""Compress a raw feature store with a codec pipeline (``configs/codec/<id>.yaml``).

    uv run python scripts/compress_store.py pca256_int8 [--source <schema_dir>] [--exclude-eval pilot]

The codec is fitted on a random sample of the raw store, never on the evaluation test area
(``--exclude-eval``). Output: ``<data>/features/<compressed_schema_id>/``.
"""

from __future__ import annotations

import argparse
import time

from satfinder.config import data_dir
from satfinder.eval.bench import blocks_outside_test
from satfinder.eval.datasets import EvalSet, default_eval_path
from satfinder.features.compress import compress_store
from satfinder.features.store import FeatureStore


def raw_stores() -> list[str]:
    base = data_dir() / "features"
    return sorted(
        d.name
        for d in base.iterdir()
        if (d / "schema.json").exists() and not (d / "codec.json").exists()
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("codec", nargs="+", help="codec id(s)")
    ap.add_argument(
        "--source", help="raw store directory name (default: the only/newest raw store)"
    )
    ap.add_argument("--fit-patches", type=int, default=200_000)
    ap.add_argument(
        "--exclude-eval",
        help="evaluation set whose test area must not be used for fitting (e.g. pilot)",
    )
    ap.add_argument("--limit-blocks", type=int)
    a = ap.parse_args()

    base = data_dir() / "features"
    name = a.source or max(raw_stores(), key=lambda n: (base / n).stat().st_mtime)
    raw = FeatureStore(base / name)
    fit_blocks = None
    if a.exclude_eval:
        fit_blocks = blocks_outside_test(raw, EvalSet.load(default_eval_path(a.exclude_eval)))
        print(
            f"fit blocks: {len(fit_blocks)} of {len(raw)} ({len(raw) - len(fit_blocks)} overlap the {a.exclude_eval} test area)"
        )
    for codec in a.codec:
        t0 = time.perf_counter()
        out = compress_store(
            raw,
            codec,
            fit_patches=a.fit_patches,
            fit_blocks=fit_blocks,
            limit_blocks=a.limit_blocks,
        )
        size = sum(f.stat().st_size for f in out.rglob("*.npy")) / 1e9
        print(f"{codec}: {out.name}  {size:.2f} GB in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
