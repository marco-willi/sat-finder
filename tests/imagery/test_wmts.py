import http.server
import io
import threading
from pathlib import Path

import pytest
from PIL import Image

from satfinder.imagery.geo import TileRange
from satfinder.imagery.mosaic import read_mosaic
from satfinder.imagery.wmts import RateLimiter, download_tiles, tile_path


def _jpeg(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture()
def server():
    """Local fake WMTS: tile (x, y) has colour (x*10, y*10, 0); y == 99 → 404; x == 98 → HTML."""
    hits: list[str] = []
    flaky: dict[str, int] = {}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # silence
            pass

        def do_GET(self):
            hits.append(self.path)
            z, y, x = self.path.strip("/").split("/")
            y, x = int(y), int(x.split(".")[0])
            if y == 99:
                self.send_response(404)
                self.end_headers()
                return
            if x == 97:  # fails twice with 503, then succeeds
                flaky[self.path] = flaky.get(self.path, 0) + 1
                if flaky[self.path] <= 2:
                    self.send_response(503)
                    self.end_headers()
                    return
            body = b"<html>nope</html>" if x == 98 else _jpeg((x * 10 % 255, y * 10 % 255, 0))
            self.send_response(200)
            self.send_header("content-type", "image/jpeg")
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/{{z}}/{{y}}/{{x}}.jpeg", hits
    srv.shutdown()


def test_download_resume_missing_retry_and_bad_content(server, tmp_path: Path) -> None:
    template, hits = server
    tiles = [(1, 2), (2, 2), (97, 2), (98, 2), (3, 99)]
    st = download_tiles(
        template, 18, tiles, tmp_path, workers=2, max_rps=0, retries=3, progress=False
    )
    assert st["downloaded"] == 3  # (1,2) (2,2) and the flaky one after 2 retries
    assert st["missing"] == 1  # 404
    assert st["failed"] == 1  # HTML instead of JPEG, never stored
    assert not tile_path(tmp_path, 18, 98, 2).exists()
    assert tile_path(tmp_path, 18, 97, 2).exists()
    n_before = len(hits)
    st2 = download_tiles(
        template, 18, tiles, tmp_path, workers=2, max_rps=0, retries=0, progress=False
    )
    assert st2["skipped"] == 3  # resumed: nothing re-downloaded
    assert len(hits) - n_before == 2  # only the missing + bad tile were requested again


def test_read_mosaic_places_tiles_and_counts_missing(server, tmp_path: Path) -> None:
    template, _ = server
    download_tiles(template, 18, [(1, 2), (2, 2), (1, 3)], tmp_path, max_rps=0, progress=False)
    img, missing = read_mosaic(tmp_path, TileRange(18, 1, 2, 2, 3))
    assert img.shape == (512, 512, 3) and missing == 1  # (2,3) was never downloaded
    assert tuple(int(v) for v in img[10, 10]) == pytest.approx(
        (10, 20, 0), abs=3
    )  # tile (1,2) top-left
    assert tuple(int(v) for v in img[10, 300]) == pytest.approx((20, 20, 0), abs=3)  # tile (2,2)
    assert tuple(img[300, 300]) == (0, 0, 0)  # missing tile (2,3) is black


def test_rate_limiter_spaces_calls() -> None:
    import time

    lim = RateLimiter(50)
    t0 = time.monotonic()
    for _ in range(11):
        lim.acquire()
    assert time.monotonic() - t0 >= 0.18  # 10 intervals of 20 ms


@pytest.mark.network
def test_real_wmts_tile_2024() -> None:
    import requests

    url = "https://mapsneu.wien.gv.at/wmts/lb2024/farbe/google3857/18/90900/143000.jpeg"
    r = requests.get(url, timeout=30)
    assert r.status_code == 200 and r.content.startswith(b"\xff\xd8\xff")
    im = Image.open(io.BytesIO(r.content))
    assert im.size == (256, 256)
