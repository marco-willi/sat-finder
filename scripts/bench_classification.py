"""B.6 — annotation efficiency: classifier / prototype quality from n labelled examples, per representation.

    uv run python scripts/bench_classification.py [--variants ...] [--ns 1 2 5 10 20 50] [--seeds 10]

For every category and n: n random train-area objects are the positives and n random background windows
(3x3 patches without the category) the explicit negatives. The Phase-2 classifier (and the plain prototype,
for reference) is trained in the representation's own space and scored on the *test* area. Mean +- sd over
seeds of AP, precision@100 and object recall@1000. ``--rerank`` additionally re-scores the classifier's top-N (``--rerank-n``, default 10000)
with a classifier trained on the *raw* embeddings (train on compressed, rerank with raw).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from satfinder.eval.bench import DEFAULT_VARIANTS, RAW_ID, make_harness, mean_sd, save_results
from satfinder.eval.metrics import average_precision, object_recall_at_k, precision_at_k


def xy_of(es, o: np.ndarray) -> np.ndarray:
    ys, xs = np.divmod(o, es.grid.w)
    return np.stack([xs + es.grid.px0, ys + es.grid.py0], axis=1).astype(np.int64)


def background_windows(es, cat: str, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """``n`` random 3x3 windows in the train area whose patches are all labelled 0 for ``cat``."""
    g, lab = es.grid, es.labels[cat]
    out: list[np.ndarray] = []
    ys, xs = np.nonzero(es.train & (lab == 0))
    while len(out) < n:
        i = int(rng.integers(len(ys)))
        y, x = ys[i], xs[i]
        win = [
            (xx, yy)
            for yy in range(y - 1, y + 2)
            for xx in range(x - 1, x + 2)
            if 0 <= yy < g.h and 0 <= xx < g.w and es.train[yy, xx] and lab[yy, xx] == 0
        ]
        if len(win) >= 6:
            out.append(np.array([(xx + g.px0, yy + g.py0) for xx, yy in win], dtype=np.int64))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    ap.add_argument("--ns", nargs="+", type=int, default=[1, 2, 5, 10, 20, 50])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument(
        "--rerank",
        nargs="*",
        default=[],
        help="variants to evaluate with raw reranking of the top-1000",
    )
    ap.add_argument("--rerank-n", type=int, default=10000, help="shortlist size for --rerank")
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--eval", default="pilot", help="evaluation area: <data>/eval/<area>/eval.npz")
    ap.add_argument("--out", default="classification")
    a = ap.parse_args()
    ids = [RAW_ID] + [v for v in a.variants if v != RAW_ID]
    h = make_harness(ids, eval_name=a.eval)
    es, area = h.es, h.area
    cats = a.categories or es.categories
    res: dict = {}
    t0 = time.time()

    def configs():
        for cat in cats:
            train_objs = es.split_objects(cat, "train")
            for n in a.ns:
                if n <= len(train_objs):
                    for seed in range(a.seeds):
                        rng = np.random.default_rng(1000 * seed + n)
                        pos_xy = [
                            xy_of(es, train_objs[i])
                            for i in rng.choice(len(train_objs), n, replace=False)
                        ]
                        yield cat, n, seed, pos_xy, background_windows(es, cat, n, rng)

    def record(key: str, scores: np.ndarray, cat: str) -> None:
        r = res.setdefault(key, {"AP": [], "P@100": [], "objR@1000": []})
        r["AP"].append(average_precision(scores, area.labels[cat]))
        r["P@100"].append(precision_at_k(scores, area.labels[cat], 100))
        r["objR@1000"].append(object_recall_at_k(scores, area.objects[cat], 1000))

    # variant-major so that only the raw features and one variant are in memory at a time
    for v in ids:
        for cat, n, seed, pos_xy, neg_xy in configs():
            pos, neg = h.objects_features(v, pos_xy), h.objects_features(v, neg_xy)
            cls_scores, _ = h.classifier_scores(v, pos, neg, seed=seed)
            record(f"{v}|classifier|{cat}|{n}", cls_scores, cat)
            record(f"{v}|prototype|{cat}|{n}", h.prototype_scores(v, pos, neg), cat)
            if v in a.rerank:
                rawp, rawn = h.objects_features(RAW_ID, pos_xy), h.objects_features(RAW_ID, neg_xy)
                raw_scores, _ = h.classifier_scores(RAW_ID, rawp, rawn, seed=seed)
                top = np.argsort(-cls_scores, kind="stable")[: a.rerank_n]
                rr = np.full_like(raw_scores, -np.inf)
                rr[top] = raw_scores[
                    top
                ]  # the raw classifier decides inside the compressed shortlist
                record(f"{v}|classifier+rerank|{cat}|{n}", rr, cat)
        if v != RAW_ID:
            h.drop(v)
        print(f"  {v}: done ({time.time() - t0:.0f}s)", flush=True)
    summary = {k: {m: mean_sd(vals) for m, vals in d.items()} for k, d in res.items()}
    meta = {
        "eval": a.eval,
        "variants": ids,
        "ns": a.ns,
        "seeds": a.seeds,
        "categories": cats,
        "rerank": a.rerank,
        "rerank_n": a.rerank_n,
        "background": "random patches from the train-side eval-grid blocks (same for every variant)",
        "test_patches": int(len(area.xy)),
    }
    print("wrote", save_results(a.out, {"meta": meta, "results": summary}))


if __name__ == "__main__":
    main()
