"""B.8 — end-to-end discovery latency, CPU-Basic-like (2 pinned cores, 2 BLAS threads), or on a live app.

    # in-process on a local store (the B.8 numbers):
    uv run python -u scripts/bench_discover.py [--features <schema_dir>] [--seeds 10] [--cpus 0,1]
    # write the seed boxes once, then run against the Space (G1 search time and map bound):
    uv run python -u scripts/bench_discover.py --write-seeds logs/bench_seeds.json
    uv run python -u scripts/bench_discover.py --url https://<space>.hf.space \\
        --seeds-file logs/bench_seeds.json [--concurrency 2 --tile-burst 50]

Each seed is two rounds of ``/api/discover``: round 1 = quick match from the seed box, round 2 = the
trained finder after labelling the first candidates (2 pos incl. the seed, 2 neg). Latency is
measured end to end at the client. In-process mode also reports open/preload time and peak RSS.

``--url`` mode: ``--concurrency N`` runs N clients at once over the same seeds; ``--tile-burst K``
registers an overlay per client and fetches K overlay tiles (levels 0..2) around the seed while the
searches run, after measuring the same tiles idle. A private Space needs ``HF_TOKEN``.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.request
import uuid

# 2 BLAS threads (CPU Basic): must be set before numpy is imported (numpy is imported in main()).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"


def rss_mb(key: str = "VmRSS") -> float:
    with open("/proc/self/status") as f:
        return int(next(ln for ln in f if ln.startswith(key)).split()[1]) / 1024


def pct(v: list[float], q: float) -> float | None:
    import numpy as np

    return float(np.percentile(v, q)) if v else None


class Http:
    """POST/GET JSON against a live app (keeps the timing at the client)."""

    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        token = os.environ.get("HF_TOKEN")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={**self.headers, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())

    def get(self, path: str) -> int:
        req = urllib.request.Request(self.base + path, headers=self.headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read()
            return r.status


def box(x: float, y: float, p: int) -> list[float]:
    return [float(x * p), float(y * p), float(x * p + p), float(y * p + p)]


def make_seeds(store, n: int) -> list[dict]:
    """``n + 1`` seeds (the first is a warm-up): a seed box plus 3 spare negative boxes each."""
    import numpy as np

    p = store.schema.patch_size
    rng = np.random.default_rng(0)
    px, py = store.sample_patches(n + 1, rng)
    out = []
    for i in range(n + 1):
        qx, qy = store.sample_patches(3, rng)
        out.append({"seed": box(px[i], py[i], p),
                    "spare_neg": [box(x, y, p) for x, y in zip(qx, qy, strict=True)]})  # fmt: skip
    return out


def run_rounds(post, seeds: list[dict], client_id: str, log=print) -> dict:
    """Two discovery rounds per seed; returns per-round latencies (warm-up excluded)."""
    r1, r2, n1, n2 = [], [], [], []
    seq = 0
    for i, s in enumerate(seeds):
        seed = {"box": s["seed"], "label": "pos", "source": "seed"}
        seq += 1
        t0 = time.perf_counter()
        d = post("/api/discover", {"annotations": [seed], "client_id": client_id, "seq": seq})
        t1 = time.perf_counter() - t0
        cands = d.get("candidates", [])
        anns = [seed] + [
            {"box": c["box"], "label": "pos" if j == 0 else "neg", "source": "candidate"}
            for j, c in enumerate(cands[:3])
        ]
        if len(anns) < 4:  # too few candidates: add spare negatives so the classifier still runs
            anns += [{"box": b, "label": "neg"} for b in s["spare_neg"][: 4 - len(anns)]]
            anns[1]["label"] = "pos"
        seq += 1
        t0 = time.perf_counter()
        d2 = post("/api/discover", {"annotations": anns, "client_id": client_id, "seq": seq})
        t2 = time.perf_counter() - t0
        if i:
            r1.append(t1)
            r2.append(t2)
            n1.append(len(cands))
            n2.append(len(d2.get("candidates", [])))
        log(f"  [{client_id[:6]}] seed {i}: prototype {t1:.2f}s ({len(cands)} cand.)  "
            f"classifier {t2:.2f}s ({len(d2.get('candidates', []))} cand., "
            f"{d2.get('iteration', {}).get('info', {}).get('retriever', '?')})")  # fmt: skip
    return {"prototype": r1, "classifier": r2, "n_prototype": n1, "n_classifier": n2}


def tile_paths(http: Http, seed_box: list[float], n: int, neg_weight: float = 0.5) -> list[str]:
    """Register a quick-match overlay at the seed and list ``n`` tiles around it (levels 0..2).

    A different ``neg_weight`` gives a new query id, so its tiles are computed, not served from the
    server's tile cache."""
    q = http.post("/api/heat/query", {"annotations": [{"box": seed_box, "label": "pos"}],
                                      "neg_weight": neg_weight})  # fmt: skip
    tp = q["tile_patches"] * 16  # tile side in global px at level 0 (patch size 16)
    max_k = min(int(q.get("max_k", 2)), 2)
    cx, cy = (seed_box[0] + seed_box[2]) / 2, (seed_box[1] + seed_box[3]) / 2
    out = []
    r = 0
    while len(out) < n:
        for k in range(max_k + 1):
            side = tp * 2**k
            tx0, ty0 = int(cx // side), int(cy // side)
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) == r:
                        out.append(f"/api/heat/{q['id']}/{k}/{tx0 + dx}/{ty0 + dy}.png")
        r += 1
    return out[:n]


def time_tiles(http: Http, paths: list[str]) -> list[float]:
    out = []
    for path in paths:
        t0 = time.perf_counter()
        http.get(path)
        out.append(time.perf_counter() - t0)
    return out


def main_url(a) -> dict:
    http = Http(a.url)
    with open(a.seeds_file) as f:
        seeds = json.load(f)[: a.seeds + 1]
    info = json.loads(urllib.request.urlopen(
        urllib.request.Request(http.base + "/api/info", headers=http.headers), timeout=60).read())  # fmt: skip
    print(f"{a.url}: phase {info.get('phase')}, {info.get('n_blocks')} blocks, "
          f"{a.concurrency} client(s), tile burst {a.tile_burst}", flush=True)  # fmt: skip
    idle, busy = [], []
    if a.tile_burst:
        idle = time_tiles(http, tile_paths(http, seeds[0]["seed"], a.tile_burst))
    results: list[dict] = [{}] * a.concurrency
    lock = threading.Lock()

    def client(i: int) -> None:
        res = run_rounds(http.post, seeds, uuid.uuid4().hex,
                         log=lambda m: (lock.acquire(), print(m, flush=True), lock.release()))  # fmt: skip
        results[i] = res

    threads = [threading.Thread(target=client, args=(i,)) for i in range(a.concurrency)]
    for t in threads:
        t.start()
    if a.tile_burst:
        time.sleep(0.5)  # let the searches start
        n = 0
        while any(t.is_alive() for t in threads):
            n += 1
            fresh = tile_paths(http, seeds[0]["seed"], a.tile_burst, 0.5 + 0.001 * n)
            busy += time_tiles(http, fresh)
    for t in threads:
        t.join()
    return {
        "url": a.url,
        "phase": info.get("phase"),
        "concurrency": a.concurrency,
        "per_client": [
            {
                "prototype_p50": pct(r["prototype"], 50),
                "prototype_p95": pct(r["prototype"], 95),
                "classifier_p50": pct(r["classifier"], 50),
                "classifier_p95": pct(r["classifier"], 95),
            }
            for r in results
        ],
        "round_p95_all": pct([x for r in results for x in r["prototype"] + r["classifier"]], 95),
        "tile_idle_p95": pct(idle, 95),
        "tile_busy_p95": pct(busy, 95),
        "tiles_idle": len(idle),
        "tiles_busy": len(busy),
        "seeds": a.seeds,
    }


def main_local(a) -> dict:
    os.sched_setaffinity(0, {int(c) for c in a.cpus.split(",")})

    import numpy as np
    from fastapi.testclient import TestClient

    from satfinder.app.api import create_app
    from satfinder.config import data_dir
    from satfinder.features.codec_store import open_store

    base = data_dir() / "features"
    if a.features:
        root = base / a.features
    else:
        codec = a.codec or _deploy_codec()
        root = next(
            d
            for d in base.iterdir()
            if (d / "codec.json").exists()
            and json.loads((d / "codec.json").read_text())["id"] == codec
        )
    rss0 = rss_mb()
    t0 = time.perf_counter()
    store = open_store(root)
    if a.write_seeds:
        seeds = make_seeds(store, a.seeds)
        with open(a.write_seeds, "w") as f:
            json.dump(seeds, f)
        print(f"wrote {len(seeds)} seeds of {root.name} to {a.write_seeds}")
        raise SystemExit(0)
    held = store.preload()
    t_load = time.perf_counter() - t0
    client = TestClient(create_app(store, wmts_template="http://x/{z}/{y}/{x}.jpeg"))
    print(f"{root.name}: {len(store)} blocks, preloaded {held / 1e9:.2f} GB in {t_load:.1f}s "
          f"(RSS +{rss_mb() - rss0:.0f} MB) on cpus {a.cpus}", flush=True)  # fmt: skip
    res = run_rounds(
        lambda path, body: client.post(path, json=body).json(),
        make_seeds(store, a.seeds),
        "local",
        log=lambda m: print(m, flush=True),
    )
    return {
        "store": root.name,
        "blocks": len(store),
        "cpus": a.cpus,
        "preload_gb": held / 1e9,
        "load_s": t_load,
        "rss_peak_mb": rss_mb("VmHWM"),
        "prototype_p50": pct(res["prototype"], 50),
        "prototype_p95": pct(res["prototype"], 95),
        "classifier_p50": pct(res["classifier"], 50),
        "classifier_p95": pct(res["classifier"], 95),
        "candidates_mean": [
            float(np.mean(res["n_prototype"])),
            float(np.mean(res["n_classifier"])),
        ],
        "seeds": a.seeds,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--features", help="store directory name under <data>/features")
    ap.add_argument("--codec", default=None, help="pick the compressed store with this codec id")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--cpus", default="0,1")
    ap.add_argument("--out", default="discover")
    ap.add_argument("--url", help="run against a live app instead of in-process")
    ap.add_argument("--seeds-file", help="--url mode: seed boxes written with --write-seeds")
    ap.add_argument("--write-seeds", help="write --seeds seed boxes of the local store and exit")
    ap.add_argument("--concurrency", type=int, default=1, help="--url mode: clients at once")
    ap.add_argument("--tile-burst", type=int, default=0, help="--url mode: overlay tiles per pass")
    a = ap.parse_args()
    if a.url and not a.seeds_file:
        ap.error("--url needs --seeds-file (write it once with --write-seeds)")
    res = main_url(a) if a.url else main_local(a)
    print(json.dumps(res, indent=1))
    from satfinder.eval.bench import save_results

    print("wrote", save_results(a.out + ("_url" if a.url else ""), res))


def _deploy_codec() -> str:
    from satfinder.deploy import load_deploy

    return load_deploy().codec


if __name__ == "__main__":
    main()
