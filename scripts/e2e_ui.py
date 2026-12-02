"""End-to-end check of the v2 viewer in headless Chromium (not part of pytest: needs a browser).

    # terminal 1 (a throw-away session DB):
    uv run python scripts/serve.py --region vienna_pilot_inner --port 7860 --sessions /tmp/e2e.db --preload
    # terminal 2:
    uvx --from playwright python scripts/e2e_ui.py

Scenario: click + Alt-drag examples on the Donaukanal (each label starts a search) -> check the
gallery crops -> batch-label "Like this" / "Not this" (auto-search) -> the trained finder takes over ->
Advanced panel: selection modes, compare -> reload (empty class; saved one picked from the list) -> server mirror (local only) ->
export / import / bad import. See docs/environment.md for installing Chromium.

Against a deployed app (the Space; a private Space needs HF_TOKEN in the environment):

    uvx --from playwright python scripts/e2e_ui.py --url https://<user>-<space>.hf.space --cold

``--cold`` first wakes the app and times "first request -> first search answered" (G1 cold start:
<= 60 s), polling ``/api/health``. A JSON report goes to ``logs/e2e/<timestamp>.json``.
"""

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:7860", help="base URL of the app")
ap.add_argument("--cold", action="store_true", help="time the wake-up before the scenario")
ap.add_argument("--report-dir", default="logs/e2e")
args = ap.parse_args()
BASE = args.url.rstrip("/")
TOKEN = os.environ.get("HF_TOKEN")
HEADERS = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
COLD_LIMIT_S = 60.0  # G1 cold start

gx, gy = 2288004 * 16 + 8, 1454302 * 16 + 8  # a water patch in the Donaukanal
report: dict = {"url": BASE, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "cold": None}
failures: list[str] = []


def http(path: str, body: dict | None = None, timeout: float = 120.0):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={**HEADERS, **({"Content-Type": "application/json"} if body is not None else {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def cold_start() -> dict:
    """First request -> served phase -> first search answered (seconds, client clock)."""
    t0 = time.time()
    out: dict = {"phases": []}
    deadline = t0 + 600
    while time.time() < deadline:
        try:
            _, raw = http("/api/health", timeout=30)
            h = json.loads(raw)
        except Exception:  # the Space may answer with its own wake-up page or a 50x first
            time.sleep(1)
            continue
        if not out["phases"] or out["phases"][-1][0] != h.get("phase"):
            out["phases"].append([h.get("phase"), round(time.time() - t0, 1)])
        if h.get("phase") in ("ready", "default", "full"):
            out["served_s"] = round(time.time() - t0, 1)
            out["server_timings"] = h.get("timings")
            break
        if h.get("phase") == "degraded" and not h.get("n_blocks"):
            raise SystemExit(f"app degraded before serving anything: {h}")
        time.sleep(1)
    else:
        raise SystemExit("no store served within 600 s")
    status, _ = http("/api/topk", {"points": [{"gx": gx, "gy": gy}], "k": 10})
    out["first_search_s"] = round(time.time() - t0, 1)
    out["first_search_status"] = status
    return out


if args.cold:
    report["cold"] = cold_start()
    print("0 cold start:", report["cold"])
    if report["cold"]["first_search_s"] > COLD_LIMIT_S:
        failures.append(f"cold start {report['cold']['first_search_s']} s > {COLD_LIMIT_S} s")

_, _raw = http("/api/info")
SESSIONS = json.loads(_raw).get("sessions_enabled", False)
t_scenario = time.time()
logs = []
with sync_playwright() as p:
    b = p.chromium.launch()
    ctx = b.new_context(
        viewport={"width": 1500, "height": 950}, accept_downloads=True, extra_http_headers=HEADERS
    )
    pg = ctx.new_page()
    pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}") if m.type == "error" else None)
    pg.on("pageerror", lambda e: logs.append(f"PAGEERROR: {e}"))
    pg.goto(f"{BASE}/static/v2/index.html")
    pg.wait_for_function(
        "window.viewer && window.satfinder && window.satfinder.session", timeout=30000
    )
    print("1 status:", pg.inner_text("#status"))
    intro = pg.is_visible("#intro")
    print("1a intro shown on the first visit:", intro, "| boxes on:", pg.is_checked("#showcands"))
    if not intro:
        failures.append("the intro pop-up did not show on the first visit")
    pg.click("#intro-close")
    if pg.is_visible("#intro"):
        failures.append("the intro pop-up did not close")
    pg.fill("#name", "water")
    pg.dispatch_event("#name", "change")
    pg.evaluate(
        "([gx,gy]) => { const v = window.viewer.viewport; v.fitBounds(v.imageToViewportRectangle(gx-900, gy-560, 1800, 1120), true); }",
        [gx, gy],
    )
    pg.wait_for_timeout(4000)
    pos = pg.evaluate(
        """([gx, gy]) => { const v = window.viewer.viewport; const px = v.pixelFromPoint(v.imageToViewportCoordinates(gx, gy), true);
        const r = document.getElementById('viewer').getBoundingClientRect(); return [px.x + r.left, px.y + r.top]; }""",
        [gx, gy],
    )
    pg.mouse.click(*pos)
    pg.wait_for_timeout(300)
    pg.keyboard.down("Alt")
    pg.mouse.move(pos[0] + 60, pos[1] - 10)
    pg.mouse.down()
    pg.mouse.move(pos[0] + 120, pos[1] + 10, steps=5)
    pg.mouse.up()
    pg.keyboard.up("Alt")
    pg.wait_for_timeout(500)
    print(
        "2 annotations:",
        pg.evaluate(
            "window.satfinder.session.annotations.map(a => [a.label, a.box.map(Math.round)])"
        ),
    )
    # every label starts a search after 300 ms; "Find similar" is the manual re-run
    pg.wait_for_function("window.satfinder.rounds >= 1", timeout=60000)
    pg.click("#find")
    pg.wait_for_function(
        "window.satfinder.rounds >= 2 && window.satfinder.candidates.length > 0", timeout=60000
    )
    print(
        "3 candidates:",
        pg.evaluate("window.satfinder.candidates.length"),
        "|",
        pg.inner_text("#status"),
    )
    pg.wait_for_timeout(6000)
    drawn = pg.evaluate("""() => [...document.querySelectorAll('.card canvas')].slice(0, 12).map(c => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let mn = 255, mx = 0;
        for (let i = 0; i < d.length; i += 40) { mn = Math.min(mn, d[i]); mx = Math.max(mx, d[i]); } return mx - mn > 40; }).filter(Boolean).length""")
    print(
        "4 gallery cards:",
        pg.locator(".card").count(),
        "| crops with image content (of first 12):",
        drawn,
    )
    pg.screenshot(path="/tmp/satfinder_e2e_1.png")
    ids = pg.evaluate("window.satfinder.candidates.map(c => c.id)")
    for i in range(3):
        pg.locator(".card").nth(i).click()
    print("5 selected:", pg.inner_text("#lpos"))
    rounds = pg.evaluate("window.satfinder.rounds")
    pg.click("#lpos")
    pg.wait_for_function(f"window.satfinder.rounds > {rounds}", timeout=60000)
    pg.wait_for_timeout(1500)
    ids2 = pg.evaluate("window.satfinder.candidates.map(c => c.id)")
    print(
        "6 after labelling 3 positive: candidates",
        len(ids2),
        "| labelled ids reappear?",
        bool(set(ids[:3]) & set(ids2)),
        "|",
        pg.inner_text("#status")[:110],
    )
    for i in range(2):
        pg.locator(".card").nth(i).click()
    rounds = pg.evaluate("window.satfinder.rounds")
    pg.click("#lneg")
    pg.wait_for_function(f"window.satfinder.rounds > {rounds}", timeout=60000)
    pg.wait_for_timeout(1000)
    print(
        "7 session:",
        pg.evaluate(
            "({n: window.satfinder.session.annotations.length, rounds: window.satfinder.rounds, c: document.getElementById('counts').textContent})"
        ),
    )
    pg.screenshot(path="/tmp/satfinder_e2e_2.png")
    # --- the trained finder takes over after 2 Like + 2 Not labels -----------------------------------------
    status_txt = pg.inner_text("#status")
    print("7a status:", status_txt[:110])
    if "Trained finder" not in status_txt:
        failures.append("status line does not name the trained finder after 2 Like + 2 Not")
    pg.click("#advanced summary")  # selection, compare and run info live in the Advanced panel
    info_txt = pg.inner_text("#runinfo")
    print("7b run info:", info_txt)
    assert "Trained finder" in info_txt, "auto method should have switched to the trained finder"
    pg.select_option("#selection", "diverse")
    pg.click("#find")
    pg.wait_for_function(
        "document.getElementById('runinfo').textContent.includes('most diverse')", timeout=60000
    )
    print(
        "7c diverse selection:",
        pg.inner_text("#runinfo")[:100],
        "|",
        pg.evaluate("window.satfinder.candidates.length"),
        "candidates",
    )
    pg.select_option("#selection", "uncertain")
    pg.click("#find")
    pg.wait_for_function(
        "document.getElementById('runinfo').textContent.includes('most uncertain')", timeout=60000
    )
    print(
        "7d uncertain selection:", pg.evaluate("window.satfinder.candidates.length"), "candidates"
    )
    pg.select_option("#selection", "top")
    pg.click("#cmp")
    pg.wait_for_selector("#compare .col", timeout=60000)
    pg.wait_for_timeout(3000)
    cols = pg.locator("#compare .col").count()
    cards = pg.locator("#compare .card").count()
    head = pg.inner_text("#compare .sub")
    print("7e compare view:", cols, "columns,", cards, "cards |", head[:140])
    pg.screenshot(path="/tmp/satfinder_e2e_compare.png")
    pg.click("#use-l")
    pg.wait_for_function(
        "document.getElementById('compare').style.display === 'none'", timeout=30000
    )
    pg.wait_for_function(
        "document.getElementById('runinfo').textContent.includes('Trained finder')", timeout=60000
    )
    print(
        "7f after 'Use trained finder':",
        pg.evaluate("window.satfinder.session.params.retriever"),
        "|",
        pg.inner_text("#runinfo")[:60],
    )
    sid = pg.evaluate("window.satfinder.session.id")
    pg.reload()
    pg.wait_for_function("window.satfinder && window.satfinder.session", timeout=60000)
    pg.wait_for_timeout(1500)
    js = "({id: window.satfinder.session.id, name: window.satfinder.session.name, n: window.satfinder.session.annotations.length})"
    fresh = pg.evaluate(js)
    print("8 after reload (empty new class):", fresh, "|", pg.inner_text("#status")[:80])
    if fresh["n"] or fresh["id"] == sid:
        failures.append("the page did not open on an empty new class")
    pg.select_option("#sessions", sid)
    pg.wait_for_timeout(1500)
    r = pg.evaluate(js)
    print("8b class picked from the list:", r, "|", pg.inner_text("#status")[:80])
    if r["id"] != sid or not r["n"]:
        failures.append("the saved class did not come back from the class list")
    if SESSIONS:  # the SQLite mirror exists only locally (the Space keeps sessions in the browser)
        time.sleep(1)
        srv = json.loads(http(f"/api/sessions/{sid}")[1])
        print(
            "9 server copy: name",
            srv["name"],
            "| annotations",
            len(srv["annotations"]),
        )
    with pg.expect_download() as dl:
        pg.click("#export")
    with open(dl.value.path()) as f:
        data = json.load(f)
    print(
        "10 export:",
        data["format"],
        data["version"],
        len(data["session"]["annotations"]),
        "annotations",
    )
    data["session"]["id"] = "imported0001"
    data["session"]["name"] = "imported"
    import_path = Path(tempfile.gettempdir()) / "satfinder_import_me.json"
    import_path.write_text(json.dumps(data))
    pg.set_input_files("#file", str(import_path))
    pg.wait_for_timeout(800)
    print(
        "11 import ->",
        pg.evaluate("window.satfinder.session.name"),
        pg.evaluate("window.satfinder.session.annotations.length"),
        "| sessions in list:",
        pg.locator("#sessions option").count(),
    )
    pg.set_input_files(
        "#file", {"name": "bad.json", "mimeType": "application/json", "buffer": b'{"format":"x"}'}
    )
    pg.wait_for_timeout(500)
    print("12 bad import:", pg.inner_text("#status"))
    if "import failed" not in pg.inner_text("#status"):
        failures.append("a bad import file was not refused")
    b.close()
errors = [m for m in logs if "Tile" not in m]
print("console errors:", errors[:5] or "none")
report["scenario_s"] = round(time.time() - t_scenario, 1)
report["console_errors"] = errors
report["failures"] = failures
out = Path(args.report_dir)
out.mkdir(parents=True, exist_ok=True)
(out / f"{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(report, indent=2))
if failures:
    print("FAILED:", "; ".join(failures))
    sys.exit(1)
