"""First-minute browser test (G1, design publish_demo.md item 45), in headless Chromium.

    uvx --from playwright python scripts/e2e_first_minute.py                       # local app
    uvx --from playwright python scripts/e2e_first_minute.py --url https://<user>-<space>.hf.space --cold

The path a first-time visitor takes, timed from the page being ready:

1. open the page, close the intro pop-up;
2. press the first "Try it" button (a preset showcase) and wait for its results;
3. click the centre of the first result on the map ("Like this" is the default label): a quick match;
4. mark one more result "Like this" and two "Not this" in the gallery: the trained finder takes over.

It fails (exit 1) when the whole path takes more than 60 s, when the status line does not name the
trained finder at the end, on a browser error, or (with ``--cold``) when the first search is answered
more than 60 s after the first request to the sleeping app. ``--cold`` first wakes the app by polling
``/api/health`` and times the first preset search (what a visitor's "Try it" asks for). It does not
judge accuracy. A JSON report goes to ``logs/e2e/first_minute_<timestamp>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:7860", help="base URL of the app")
ap.add_argument("--cold", action="store_true", help="time the wake-up before the scenario")
ap.add_argument("--report-dir", default="logs/e2e")
ap.add_argument("--headed", action="store_true", help="show the browser")
args = ap.parse_args()
BASE = args.url.rstrip("/")
TOKEN = os.environ.get("HF_TOKEN")
HEADERS = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
LIMIT_S = 60.0  # G1: first-minute path and cold start
SERVED = ("ready", "default", "loading", "full")  # phases in which searches are answered

report: dict = {"url": BASE, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "cold": None}
failures: list[str] = []


def http(path: str, body: dict | None = None, timeout: float = 120.0):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={**HEADERS, **({"Content-Type": "application/json"} if body is not None else {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def cold_start() -> dict:
    """First request -> served phase -> first preset search answered (seconds, client clock)."""
    t0 = time.time()
    out: dict = {"phases": []}
    while time.time() < t0 + 600:
        try:
            _, h = http("/api/health", timeout=30)
        except Exception:  # the Space may answer with its own wake-up page or a 50x first
            time.sleep(1)
            continue
        if not out["phases"] or out["phases"][-1][0] != h.get("phase"):
            out["phases"].append([h.get("phase"), round(time.time() - t0, 1)])
        if h.get("phase") in SERVED:
            out["served_s"] = round(time.time() - t0, 1)
            break
        if h.get("phase") == "degraded" and not h.get("n_blocks"):
            raise SystemExit(f"app degraded before serving anything: {h}")
        time.sleep(1)
    else:
        raise SystemExit("no store served within 600 s")
    _, info = http("/api/info")
    presets = info.get("presets") or []
    if not presets:
        raise SystemExit("--cold needs a preset (the first search a visitor runs is 'Try it')")
    variant = info["variants"][0]["name"]
    _, d = http(f"/api/presets/{presets[0]['name']}/discover", {"variant": variant})
    out["first_search_s"] = round(time.time() - t0, 1)
    out["first_search_results"] = d.get("n_candidates")
    return out


if args.cold:
    report["cold"] = cold_start()
    print("0 cold start:", report["cold"])
    if report["cold"]["first_search_s"] > LIMIT_S:
        failures.append(f"cold start: first search after {report['cold']['first_search_s']} s")

steps: dict[str, float] = {}
errors: list[str] = []
with sync_playwright() as p:
    b = p.chromium.launch(headless=not args.headed)
    ctx = b.new_context(viewport={"width": 1500, "height": 950}, extra_http_headers=HEADERS)
    pg = ctx.new_page()
    pg.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))
    pg.goto(f"{BASE}/static/v2/index.html")
    pg.wait_for_function(
        "window.viewer && window.satfinder && window.satfinder.session", timeout=120000
    )
    t0 = time.time()
    mark = lambda name: steps.__setitem__(name, round(time.time() - t0, 2))  # noqa: E731

    # 1. intro
    if pg.is_visible("#intro"):
        pg.click("#intro-close")
    mark("intro closed")

    # 2. "Try it": the first preset
    rounds = pg.evaluate("window.satfinder.rounds")
    pg.locator("#try-buttons button").first.click()
    pg.wait_for_function(
        "window.satfinder.showcase && window.satfinder.candidates.length > 0", timeout=60000
    )
    mark("showcase answered")
    showcase = pg.evaluate("window.satfinder.showcase.name")
    box = pg.evaluate("window.satfinder.candidates[0].box")
    print(f"2 showcase '{showcase}': {pg.evaluate('window.satfinder.candidates.length')} results")

    # 3. click the centre of the first result on the map
    pg.evaluate(
        """(b) => { const v = window.viewer.viewport, w = Math.max(b[2] - b[0], 200), h = Math.max(b[3] - b[1], 200);
        v.fitBounds(v.imageToViewportRectangle((b[0] + b[2]) / 2 - 1.5 * w, (b[1] + b[3]) / 2 - 1.5 * h, 3 * w, 3 * h), true); }""",
        box,
    )
    pg.wait_for_timeout(300)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    pos = pg.evaluate(
        """([x, y]) => { const v = window.viewer.viewport; const p = v.pixelFromPoint(v.imageToViewportCoordinates(x, y), true);
        const r = document.getElementById('viewer').getBoundingClientRect(); return [p.x + r.left, p.y + r.top]; }""",
        [cx, cy],
    )
    rounds = pg.evaluate("window.satfinder.rounds")
    pg.mouse.click(*pos)
    pg.wait_for_function(
        f"window.satfinder.rounds > {rounds} && window.satfinder.candidates.length > 0 && !window.satfinder.showcase",
        timeout=60000,
    )
    mark("quick match answered")
    print("3 quick match:", pg.inner_text("#status")[:100])

    # 4. one more Like, then two Not, from the gallery
    for sel, button in ((range(0, 1), "#lpos"), (range(0, 2), "#lneg")):
        for i in sel:
            pg.locator(".card").nth(i).click()
        rounds = pg.evaluate("window.satfinder.rounds")
        pg.click(button)
        pg.wait_for_function(f"window.satfinder.rounds > {rounds}", timeout=60000)
    pg.wait_for_function(
        "document.getElementById('status').textContent.includes('Trained finder')", timeout=60000
    )
    mark("trained finder answered")
    status = pg.inner_text("#status")
    counts = pg.inner_text("#counts")
    print("4 trained finder:", status[:100], "|", counts)
    if "Trained finder" not in status:
        failures.append("the status line does not name the trained finder")
    b.close()

total = steps.get("trained finder answered", float("inf"))
print("steps (s from page ready):", steps)
if total > LIMIT_S:
    failures.append(f"first-minute path took {total} s (> {LIMIT_S} s)")
errors = [e for e in errors if "Tile" not in e]  # base-map tiles come from the Vienna WMTS
if errors:
    failures.append(f"browser errors: {errors[:5]}")
report.update({"steps": steps, "total_s": total, "failures": failures})
out = Path(args.report_dir) / f"first_minute_{time.strftime('%Y%m%d-%H%M%S')}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(report, indent=1))
print(f"{'FAILED' if failures else 'PASSED'} ({total} s); report {out}")
for f in failures:
    print("  -", f)
sys.exit(1 if failures else 0)
