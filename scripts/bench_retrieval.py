"""B.5 — retrieval quality of each representation vs the raw fp16 baseline, and vs the ground truth.

    uv run python scripts/bench_retrieval.py [--variants a b c] [--queries 20] [--out retrieval]

For every category, ``--queries`` random prototypes from *train-area* objects are scored on the *test
area* with every representation. Reported (mean over queries):
  agreement with the raw ranking: top-k overlap (k = 10/100/1000), Spearman on the raw top-1000, NDCG@100, RBO@100
  ground truth: average precision, precision@100, object recall@1000
  two-stage: compressed top-N, re-scored with the raw embeddings (N = 100/1000/10000) -> AP and overlap
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from satfinder.eval.bench import DEFAULT_VARIANTS, RAW_ID, make_harness, mean_sd, save_results
from satfinder.eval.metrics import (
    average_precision,
    ndcg_at_k,
    object_recall_at_k,
    precision_at_k,
    rbo,
    spearman_top,
    topk_overlap,
)

KS = (10, 100, 1000)
NS = (100, 1000, 10000)


def object_xy(es, cat: str, o: np.ndarray) -> np.ndarray:
    ys, xs = np.divmod(o, es.grid.w)
    return np.stack([xs + es.grid.px0, ys + es.grid.py0], axis=1).astype(np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    ap.add_argument("--queries", type=int, default=20)
    ap.add_argument("--n-objects", type=int, default=3, help="objects averaged into one prototype")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", default="pilot", help="evaluation area: <data>/eval/<area>/eval.npz")
    ap.add_argument("--out", default="retrieval")
    a = ap.parse_args()
    ids = [RAW_ID] + [v for v in a.variants if v != RAW_ID]
    h = make_harness(ids, eval_name=a.eval)
    es, area = h.es, h.area
    print(f"test patches: {len(area.xy)}; variants: {ids}", flush=True)
    acc: dict = {v: {c: {} for c in es.categories} for v in ids}

    def add(v: str, c: str, key: str, val: float) -> None:
        acc[v][c].setdefault(key, []).append(val)

    # queries: random prototypes (a few train-area objects each), identical for every representation
    queries = []
    for ci, cat in enumerate(es.categories):
        train_objs = es.split_objects(cat, "train")
        rng = np.random.default_rng(a.seed + ci)
        for _ in range(a.queries):
            pick = rng.choice(
                len(train_objs), size=min(a.n_objects, len(train_objs)), replace=False
            )
            queries.append((cat, [object_xy(es, cat, train_objs[i]) for i in pick]))
    t0 = time.time()
    ref = [
        h.prototype_scores(RAW_ID, h.objects_features(RAW_ID, g), []) for _, g in queries
    ]  # raw reference
    ref_order = [list(np.argsort(-r, kind="stable")[:100]) for r in ref]
    print(f"raw reference scores for {len(queries)} queries ({time.time() - t0:.0f}s)", flush=True)

    for v in ids:  # variant-major: only the raw features and one variant live in memory
        for qi, (cat, groups) in enumerate(queries):
            s = ref[qi] if v == RAW_ID else h.prototype_scores(v, h.objects_features(v, groups), [])
            labels, objs, r = area.labels[cat], area.objects[cat], ref[qi]
            add(v, cat, "AP", average_precision(s, labels))
            add(v, cat, "P@100", precision_at_k(s, labels, 100))
            add(v, cat, "objR@1000", object_recall_at_k(s, objs, 1000))
            for k in KS:
                add(v, cat, f"overlap@{k}", topk_overlap(s, r, k))
            add(v, cat, "spearman@1000", spearman_top(s, r, 1000))
            add(v, cat, "ndcg@100", ndcg_at_k(s, r, 100))
            add(v, cat, "rbo@100", rbo(list(np.argsort(-s, kind="stable")[:100]), ref_order[qi]))
            if v != RAW_ID:
                order = np.argsort(-s, kind="stable")
                for n_ in NS:
                    rr = np.full_like(r, -np.inf)
                    rr[order[:n_]] = r[
                        order[:n_]
                    ]  # stage 2: raw scores for the stage-1 candidates only
                    add(v, cat, f"rerank{n_}_AP", average_precision(rr, labels))
                    add(v, cat, f"rerank{n_}_overlap@100", topk_overlap(rr, r, 100))
        if v != RAW_ID:
            h.drop(v)
        print(f"  {v}: done ({time.time() - t0:.0f}s)", flush=True)

    summary = {
        v: {c: {k: mean_sd(vals) for k, vals in acc[v][c].items()} for c in es.categories}
        for v in ids
    }
    meta = {
        "queries": a.queries,
        "n_objects": a.n_objects,
        "seed": a.seed,
        "test_patches": int(len(area.xy)),
        "variants": ids,
    }
    path = save_results(a.out, {"meta": meta, "results": summary})
    print("wrote", path)
    print(
        f"\n{'variant':14s} "
        + " ".join(f"{c[:12]:>13s}" for c in es.categories)
        + "   (AP vs ground truth | top-100 overlap with raw)"
    )
    for v in ids:
        print(
            f"{v:14s} "
            + " ".join(
                f"{summary[v][c]['AP']['mean']:5.3f}|{summary[v][c]['overlap@100']['mean']:5.2f}   "
                for c in es.categories
            )
        )


if __name__ == "__main__":
    main()
