"""Resumable, polite WMTS tile downloader.

Tiles are stored once per (layer, zoom) as ``<root>/<layer>/z<zoom>/<x>/<y>.jpg`` so that regions
that overlap (demo region ⊂ pilot ⊂ all Vienna) share files. Existing files are skipped, writes are
atomic, 404s are recorded as *missing* (not retried), network errors and 5xx are retried with
exponential backoff.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import requests

from satfinder.config import Region, data_dir

USER_AGENT = "satfinder/0.0.1 (research project; contact: mwilli-dev@proton.me)"
JPEG_MAGIC = b"\xff\xd8\xff"


def tile_root(layer: str) -> Path:
    """Directory holding all tiles of one imagery layer."""
    return data_dir() / "tiles" / layer


def tile_path(root: Path, zoom: int, x: int, y: int) -> Path:
    return root / f"z{zoom}" / str(x) / f"{y}.jpg"


def tile_url(url_template: str, zoom: int, x: int, y: int) -> str:
    return url_template.format(z=zoom, x=x, y=y)


class RateLimiter:
    """Thread-safe limiter: at most ``rate`` acquisitions per second (``rate <= 0``: unlimited)."""

    def __init__(self, rate: float) -> None:
        self._interval = 1.0 / rate if rate > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def acquire(self) -> None:
        if not self._interval:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self._interval
        if wait > 0:
            time.sleep(wait)


@dataclass
class DownloadStats:
    """Outcome counts of a download run (statuses: downloaded, skipped, missing, failed)."""

    counts: Counter = field(default_factory=Counter)
    failures: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    def __getitem__(self, key: str) -> int:
        return self.counts[key]

    def summary(self) -> str:
        parts = ", ".join(f"{k}={v}" for k, v in sorted(self.counts.items()))
        return f"{parts} in {self.seconds:.0f}s"


def _fetch_one(
    session: requests.Session,
    url: str,
    dest: Path,
    limiter: RateLimiter,
    retries: int,
    timeout: float,
) -> tuple[str, str]:
    """Download one tile; returns (status, detail)."""
    if dest.exists() and dest.stat().st_size > 0:
        return "skipped", ""
    last = ""
    for attempt in range(retries + 1):
        limiter.acquire()
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 404:
                return "missing", "404"
            if r.status_code == 200:
                if not r.content.startswith(JPEG_MAGIC):
                    last = f"not a JPEG (content-type {r.headers.get('content-type')})"
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    tmp.replace(dest)
                    return "downloaded", ""
            else:
                last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        if attempt < retries:
            time.sleep(min(30.0, 0.5 * 2**attempt))
    return "failed", last


def download_tiles(
    url_template: str,
    zoom: int,
    tiles: Iterable[tuple[int, int]],
    root: Path,
    *,
    workers: int = 8,
    max_rps: float = 20.0,
    retries: int = 4,
    timeout: float = 30.0,
    progress: bool = True,
) -> DownloadStats:
    """Download ``tiles`` (x, y) into ``root``; safe to re-run (resumes)."""
    tiles = list(tiles)
    stats = DownloadStats()
    limiter = RateLimiter(max_rps)
    local = threading.local()

    def session() -> requests.Session:
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers["User-Agent"] = USER_AGENT
        return local.s

    def work(xy: tuple[int, int]) -> tuple[tuple[int, int], str, str]:
        x, y = xy
        status, detail = _fetch_one(
            session(),
            tile_url(url_template, zoom, x, y),
            tile_path(root, zoom, x, y),
            limiter,
            retries,
            timeout,
        )
        return xy, status, detail

    t0 = time.monotonic()
    bar = None
    tty = progress and sys.stderr.isatty()
    if tty:
        from tqdm import tqdm

        bar = tqdm(total=len(tiles), desc=f"tiles z{zoom}", unit="tile", smoothing=0.05)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (x, y), status, detail in pool.map(work, tiles):
            stats.counts[status] += 1
            if status in ("failed", "missing"):
                stats.failures.append({"x": x, "y": y, "status": status, "detail": detail})
            if bar:
                bar.update(1)
            elif progress and sum(stats.counts.values()) % 2000 == 0:  # log-friendly progress
                print(
                    f"  {sum(stats.counts.values())}/{len(tiles)} {dict(stats.counts)}", flush=True
                )
    if bar:
        bar.close()
    stats.seconds = time.monotonic() - t0
    return stats


def download_region(
    region: Region, tiles: Iterable[tuple[int, int]] | None = None, **kw
) -> DownloadStats:
    """Download all tiles of ``region`` (or an explicit subset ``tiles``)."""
    from satfinder.imagery.geo import tile_range

    rng = tile_range(region.bbox, region.zoom)
    return download_tiles(
        region.source.url_template,
        region.zoom,
        rng.tiles() if tiles is None else tiles,
        tile_root(region.source.layer),
        **kw,
    )


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
