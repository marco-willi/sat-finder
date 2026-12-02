"""B.4 — storage, memory and latency of each representation (2 pinned cores, one fresh process each).

    uv run python scripts/bench_system.py [--variants ...] [--store-dir <dir> ...] [--queries 15]

Per store: payload and total bytes per patch, cold open / preload time, resident memory, and the latency
of a prototype query (``scan`` of every block) and of a classifier query (train + scan), p50 / p95.
By default every store is restricted to the blocks of the evaluation grid (``--area eval``), so all
representations are timed on the same patches (and the raw all-Vienna store, larger than RAM, is never
preloaded whole); ``--area full`` measures each store as it is. Results are extrapolated linearly to all
of Vienna (10.4 M patches) with the *measured* per-patch cost.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RESULTS_TMP = Path(__file__).resolve().parents[1] / "logs"
ALL_VIENNA_PATCHES = 10_420_000  # valid z18 patches inside the city boundary (docs/phase0.md)


def child(store_dir: str, queries: int, preload: bool, blocks: list | None = None) -> dict:
    import numpy as np

    from satfinder.annotations.models import Annotation
    from satfinder.features.codec_store import open_store
    from satfinder.retrieval.linear import LogisticRetriever, build_training_set
    from satfinder.retrieval.prototypes import PrototypeRetriever, build_query
    from satfinder.retrieval.scan import scan_store

    def status_mb(key: str) -> float:
        with open("/proc/self/status") as f:
            return int(next(ln for ln in f if ln.startswith(key)).split()[1]) / 1024

    def rss_mb() -> float:
        return status_mb("VmRSS")

    base = rss_mb()
    t0 = time.perf_counter()
    store = open_store(store_dir)
    if blocks is not None:
        store.restrict([tuple(b) for b in blocks])
    t_open = time.perf_counter() - t0
    t0 = time.perf_counter()
    held = store.preload() if preload else 0
    t_pre = time.perf_counter() - t0
    out: dict = {
        "rss_after_load_mb": rss_mb() - base,
        "open_s": t_open,
        "preload_s": t_pre,
        "held_gb": held / 1e9,
        "n_blocks": len(store),
    }
    rng = np.random.default_rng(0)
    retr = PrototypeRetriever(store)
    protos, trains, scans = [], [], []
    for i in range(queries + 1):  # the first is a warm-up
        px, py = store.sample_patches(2, rng)
        q = build_query([retr.feature_at(int(px[0]), int(py[0]))])
        t0 = time.perf_counter()
        hits, _ = retr.scan(q, 0.6)
        if i:
            protos.append(time.perf_counter() - t0)
    for i in range(max(3, queries // 2) + 1):
        px, py = store.sample_patches(4, rng)
        anns = [
            Annotation(
                box=(float(px[j] * 16), float(py[j] * 16), float(px[j] * 16), float(py[j] * 16)),
                label="pos" if j < 2 else "neg",
            )
            for j in range(4)
        ]
        t0 = time.perf_counter()
        lr = LogisticRetriever().fit(build_training_set(anns, store, n_background=4000))
        t1 = time.perf_counter()
        scan_store(store, lr, 0.5)
        if i:
            trains.append(t1 - t0)
            scans.append(time.perf_counter() - t1)
    pct = lambda v, p: float(np.percentile(v, p))  # noqa: E731
    out.update(
        proto_p50=pct(protos, 50), proto_p95=pct(protos, 95), train_p50=pct(trains, 50), train_p95=pct(trains, 95),
        clf_scan_p50=pct(scans, 50), clf_scan_p95=pct(scans, 95), rss_peak_mb=status_mb("VmHWM") - base,
    )  # fmt: skip
    return out


def store_stats(d: Path, blocks: set | None = None) -> dict:
    sch = json.loads((d / "schema.json").read_text())
    recs = [json.loads(line) for line in (d / "blocks.jsonl").read_text().splitlines()]
    # a re-extracted block appears again later in the index: the last record wins (as in FeatureStore)
    recs = list({(r["bx"], r["by"]): r for r in recs}.values())
    if blocks is not None:
        recs = [r for r in recs if (r["bx"], r["by"]) in blocks]
    names = {f"{r['bx']}_{r['by']}" for r in recs}
    valid = sum(r["n_valid_tiles"] if "n_valid_tiles" in r else sum(r["valid"]) for r in recs) * 256
    files = [
        f
        for f in (d / f"z{sch['zoom']}").glob("*.npy")
        if "_".join(f.name.split(".")[0].split("_")[:2]) in names
    ]
    payload = sum(f.stat().st_size for f in files if ".invn" not in f.name)
    invn = sum(f.stat().st_size for f in files if ".invn" in f.name)
    return {"codec": sch["codec"], "dim": sch["dim"], "blocks": len(recs), "valid_patches": valid, "payload_bytes": payload, "invn_bytes": invn,
            "bytes_per_patch": payload / (len(recs) * 128 * 128), "disk_gb": (payload + invn) / 1e9}  # fmt: skip


def find_dirs(variants: list[str]) -> dict[str, Path]:
    from satfinder.eval.bench import RAW_ID, find_variant_dir, raw_store_dir
    from satfinder.features.codec_store import open_store

    raw_dir = raw_store_dir()
    raw = open_store(raw_dir)
    out: dict[str, Path] = {}
    for v in variants:
        d = raw_dir if v == RAW_ID else find_variant_dir(raw, v)
        if d is None:
            print(f"skipping {v}: not built (scripts/compress_store.py {v})")
        else:
            out[v] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--variants",
        nargs="+",
        default=[
            "fp16_1024",
            "int8_1024",
            "pca256_int8",
            "pca128_int8",
            "pca512_int8",
            "pca256_fp16",
            "tq4_1024",
            "pca256_tq4",
        ],
    )
    ap.add_argument(
        "--store-dir",
        nargs="*",
        default=[],
        help="extra stores to measure (e.g. the all-Vienna store)",
    )
    ap.add_argument("--queries", type=int, default=15)
    ap.add_argument("--cpus", default="0,1")
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--area", choices=["eval", "full"], default="eval")
    ap.add_argument("--blocks-json", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="system")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        blocks = json.loads(Path(a.blocks_json).read_text()) if a.blocks_json else None
        print(json.dumps(child(a.child, a.queries, not a.no_preload, blocks)))
        return

    from satfinder.eval.bench import save_results

    dirs = find_dirs(a.variants)
    blocks = None
    if a.area == "eval":
        from satfinder.eval.bench import grid_blocks, raw_store_dir
        from satfinder.eval.datasets import EvalSet, default_eval_path
        from satfinder.features.store import FeatureStore

        blocks = set(
            grid_blocks(FeatureStore(raw_store_dir()), EvalSet.load(default_eval_path("pilot")))
        )
        bfile = RESULTS_TMP / "bench_system_blocks.json"
        bfile.parent.mkdir(parents=True, exist_ok=True)
        bfile.write_text(json.dumps(sorted(blocks)))
    for sd in a.store_dir:
        dirs[Path(sd).name] = Path(sd)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }
    rows = {}
    for name, d in dirs.items():
        st = store_stats(d, blocks)
        cmd = [
            "taskset",
            "-c",
            a.cpus,
            sys.executable,
            __file__,
            "--child",
            str(d),
            "--queries",
            str(a.queries),
        ] + (["--no-preload"] if a.no_preload else [])
        cmd += ["--blocks-json", str(bfile)] if blocks is not None else []
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if r.returncode:
            print(name, "FAILED", r.stderr[-400:])
            continue
        m = json.loads(r.stdout.strip().splitlines()[-1])
        scale = ALL_VIENNA_PATCHES / st["valid_patches"]
        rows[name] = {
            **st,
            **m,
            "all_vienna": {
                "payload_gb": st["bytes_per_patch"] * ALL_VIENNA_PATCHES / 1e9,
                "proto_s": m["proto_p50"] * scale,
                "clf_scan_s": m["clf_scan_p50"] * scale,
                "resident_gb": (m["held_gb"] * scale) if m["held_gb"] else None,
            },
        }
        print(
            f"{name:14s} {st['bytes_per_patch']:7.0f} B/patch  disk {st['disk_gb']:.2f} GB  RSS +{m['rss_after_load_mb']:.0f} MB  proto p50 {m['proto_p50']:.2f}s  train {m['train_p50']:.2f}s  scan {m['clf_scan_p50']:.2f}s  ({time.time() - t0:.0f}s)",
            flush=True,
        )
    print(
        "wrote",
        save_results(
            a.out,
            {
                "meta": {
                    "cpus": a.cpus,
                    "area": a.area,
                    "blocks": len(blocks) if blocks is not None else None,
                    "queries": a.queries,
                    "all_vienna_patches": ALL_VIENNA_PATCHES,
                },
                "results": rows,
            },
        ),
    )


if __name__ == "__main__":
    main()
