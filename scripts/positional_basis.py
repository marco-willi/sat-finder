"""Write a positional basis ``<data>/debias/<name>.npz`` (``u (D, r)``, ``sv``, ``meta``) for the
``debias`` codec stage (Phase 3.2, ``docs/insid3.md``).

    # INSID3: low-content image(s) through the backbone at the extraction window (GPU)
    uv run python scripts/positional_basis.py noise_window --kinds noise --positions window
    uv run python scripts/positional_basis.py black_window --kinds black
    # ours: positional means of real features, outside the evaluation test area (CPU)
    uv run python scripts/positional_basis.py empirical --empirical --tiles 3000
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from satfinder.config import data_dir
from satfinder.eval.bench import blocks_outside_test, raw_store_dir
from satfinder.eval.datasets import EvalSet, default_eval_path
from satfinder.features.store import FeatureStore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--kinds", nargs="+", default=["noise"], help="black gray noise hgrad vgrad")
    ap.add_argument("--positions", choices=["window", "core"], default="window")
    ap.add_argument("--empirical", action="store_true")
    ap.add_argument("--tiles", type=int, default=3000)
    ap.add_argument("--exclude-eval", default="pilot")
    a = ap.parse_args()
    raw = FeatureStore(raw_store_dir())
    if a.empirical:
        from satfinder.features.debias import empirical_positional_basis

        blocks = blocks_outside_test(raw, EvalSet.load(default_eval_path(a.exclude_eval)))
        u, sv, meta = empirical_positional_basis(raw, blocks, a.tiles)
        meta.update(method="empirical", centred=raw.center is not None, exclude_eval=a.exclude_eval)
    else:
        from satfinder.features.debias import positional_basis
        from satfinder.features.model import Backbone

        u, sv = positional_basis(Backbone(raw.schema), tuple(a.kinds), a.positions)
        meta = {
            "method": "insid3",
            "kinds": a.kinds,
            "positions": a.positions,
            "window_px": raw.schema.window_px,
        }
    meta["raw_store"] = raw.schema.schema_id
    out = data_dir() / "debias"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{a.name}.npz", u=u, sv=sv, meta=json.dumps(meta))
    e = sv**2 / (sv**2).sum()
    print(
        f"{a.name}: u {u.shape}; energy in top 4/20/64: {e[:4].sum():.2f}/{e[:20].sum():.2f}/{e[:64].sum():.2f}"
    )


if __name__ == "__main__":
    main()
