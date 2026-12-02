"""Cold starts of the Space, timed at the client (design §3, G1 cold start; plan step 7a.3).

    uv run python -u scripts/space_coldstart.py [--runs 5] [--space marco-willi/sat-finder]

A free Space only sleeps after 48 h without traffic, so each run *restarts* it through the API
(``HfApi.restart_space``, no rebuild) and times: restart call -> app answers ``/api/health`` ->
phase served -> first search answered (``/api/topk``). This is a lower bound for a real wake-up from
sleep, which adds HF's own wake-up of the container on the first request. Results go to
``logs/coldstart/<timestamp>.json``.

With option 2 (``default_store`` in deploy.yaml) the app serves the default store from its first
answer: the first search is made at the centre of the first preset's showcase box (inside the default
area), the preset's showcase round ("Try it") is timed too, and the run continues until phase ``full``
(G1: within 5 min).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

GX, GY = 2288004 * 16 + 8, 1454302 * 16 + 8  # a water patch in the Donaukanal (inside the store)
FINAL = ("ready", "full")


def get_json(url: str, body: dict | None = None, timeout: float = 30) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"} if body is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_final(base: str, limit: float = 900) -> None:
    """Wait until the running container has its final store (so a restart is recognisable)."""
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            if get_json(f"{base}/api/health").get("phase") in FINAL:
                return
        except Exception:
            pass
        time.sleep(3)
    raise SystemExit("the Space never reached a final phase")


def one_run(api, space: str, base: str, point: tuple[float, float], preset: str | None) -> dict:
    wait_final(base)
    t0 = time.time()
    api.restart_space(space)
    out: dict = {"phases": []}
    restarted = False  # the old container answers with its final phase until it is replaced
    while time.time() - t0 < 900:
        try:
            h = get_json(f"{base}/api/health")
        except Exception:
            restarted = True
            time.sleep(1)
            continue
        if h.get("phase") not in FINAL:
            restarted = True
        if not restarted:
            time.sleep(1)
            continue
        out.setdefault("app_up_s", round(time.time() - t0, 1))
        if not out["phases"] or out["phases"][-1][0] != h["phase"]:
            out["phases"].append([h["phase"], round(time.time() - t0, 1)])
        if h["phase"] in ("ready", "full", "default", "loading"):
            out["served_s"] = round(time.time() - t0, 1)
            out["server_timings"] = h["timings"]
            break
        if h["phase"] == "degraded":
            raise SystemExit(f"degraded: {h}")
        time.sleep(1)
    else:
        raise SystemExit("not served within 900 s")
    r = get_json(
        f"{base}/api/topk", {"points": [{"gx": point[0], "gy": point[1]}], "k": 10}, timeout=120
    )
    out["first_search_s"] = round(time.time() - t0, 1)
    out["first_search_hits"] = len(r.get("hits", []))
    if preset:
        t1 = time.time()
        d = get_json(f"{base}/api/presets/{preset}/discover", {}, timeout=120)
        out["showcase"] = {
            "s": round(time.time() - t1, 2),
            "n": d.get("n_candidates"),
            "server_ms": d.get("ms"),
        }
    while time.time() - t0 < 900:  # option 2: until the full store is swapped in
        h = get_json(f"{base}/api/health")
        if h["phase"] in FINAL or h["phase"] == "degraded":
            out["final_phase"], out["final_s"] = h["phase"], round(time.time() - t0, 1)
            out["server_timings"] = h["timings"]
            break
        time.sleep(2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--space", default="marco-willi/sat-finder")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    from satfinder.deploy import load_hf_token

    load_hf_token()
    from huggingface_hub import HfApi

    api = HfApi()
    base = f"https://{a.space.replace('/', '-').lower()}.hf.space"
    from satfinder.deploy import load_deploy

    cfg = load_deploy()
    point, preset = (GX, GY), None
    if cfg.option2 and cfg.presets:
        from satfinder.app.presets import read_preset
        from satfinder.config import REPO_ROOT

        preset = cfg.presets[0]
        b = read_preset(REPO_ROOT / "configs" / "presets" / f"{preset}.json").showcase.box
        point = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    runs = []
    for i in range(a.runs):
        r = one_run(api, a.space, base, point, preset)
        runs.append(r)
        print(f"run {i + 1}: {json.dumps(r)}", flush=True)
    out = Path("logs/coldstart")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"space": a.space, "runs": runs}, indent=2))
    fs = [r["first_search_s"] for r in runs]
    full = [r.get("final_s") for r in runs]
    print(f"first search: {fs} (max {max(fs)} s); final store at {full} s; wrote {path}")


if __name__ == "__main__":
    main()
