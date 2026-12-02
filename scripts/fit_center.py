"""Fit the centre of a feature store (``center.npy``): its search space becomes the centred one.

    uv run python scripts/fit_center.py [--source <schema_dir>] [--exclude-eval pilot] [--remove]

The centre is the mean unit vector of a random sample, never taken from the evaluation test area
(``--exclude-eval``). With a centre every search compares ``(u − m)/||u − m||`` instead of ``u``
(see docs/compression_benchmark.md: up to 1.8x prototype AP). PCA stores are already centred and do
not need one. ``--remove`` deletes the centre again (back to plain cosine).
"""

from __future__ import annotations

import argparse

from satfinder.config import data_dir
from satfinder.eval.bench import blocks_outside_test, raw_store_dir
from satfinder.eval.datasets import EvalSet, default_eval_path
from satfinder.features.codec_store import open_store
from satfinder.features.compress import fit_center
from satfinder.features.store import CENTER_FILE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--source", help="store directory name under <data>/features (default: newest raw)"
    )
    ap.add_argument("--fit-patches", type=int, default=200_000)
    ap.add_argument(
        "--exclude-eval", default="pilot", help="eval set whose test area is excluded ('' = none)"
    )
    ap.add_argument("--remove", action="store_true")
    a = ap.parse_args()
    root = data_dir() / "features" / a.source if a.source else raw_store_dir()
    if a.remove:
        for name in (CENTER_FILE, "center.json"):
            (root / name).unlink(missing_ok=True)
        print(f"removed the centre of {root.name}")
        return
    store = open_store(root)
    store.center = None  # fit in the uncentred space
    blocks = (
        blocks_outside_test(store, EvalSet.load(default_eval_path(a.exclude_eval)))
        if a.exclude_eval
        else None
    )
    fit_center(store, fit_patches=a.fit_patches, fit_blocks=blocks)


if __name__ == "__main__":
    main()
