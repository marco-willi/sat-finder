"""One city-wide search at a time, and at most one queued search per browser tab (ONLINE).

Design ``docs/designs/publish_demo.md`` §4. On the Space's 2 cores, two city-wide scans (or a scan and
a classifier training) side by side are both slower than one after the other, and a burst of overlay
tiles makes it worse. So every city-wide job runs on one dedicated worker thread, which then has both
BLAS threads to itself:

* ``run(client_id, seq, fn)`` queues ``fn``. The viewer sends a random per-tab ``client_id`` and an
  increasing ``seq``. When the job reaches the front of the queue and the same client has sent a
  newer ``seq`` meanwhile, the job is skipped and answers :data:`SUPERSEDED`; fast labelling therefore
  costs at most one running and one queued search per tab. A running job always finishes. A
  ``client_id`` of ``None`` (scripts, old clients) is never skipped.
* ``exclusive()`` (option 2, the store swap): blocks the worker. It waits until the running job has
  finished, holds the worker while the caller swaps the store, and lets the queued jobs run after the
  swap, on the new store.

Overlay tiles do not go through the gate (they are capped at a few blocks each, see ``heat_tiles``).
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")

PRUNE_AFTER_S = 600.0  # forget a tab's newest seq after 10 minutes without a request


class Superseded:
    """The answer of a skipped job (the viewer ignores it)."""

    def __repr__(self) -> str:
        return "SUPERSEDED"


SUPERSEDED = Superseded()


class SearchGate:
    def __init__(self, prune_after: float = PRUNE_AFTER_S) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="satfinder-search")
        self._latest: dict[str, tuple[int, float]] = {}  # client id -> (newest seq, monotonic time)
        self._lock = threading.Lock()
        self.prune_after = prune_after

    @property
    def latest(self) -> dict[str, int]:
        with self._lock:
            return {k: s for k, (s, _) in self._latest.items()}

    async def run(self, client_id: str | None, seq: int, fn: Callable[[], T]) -> T | Superseded:
        """Run ``fn`` on the search worker; :data:`SUPERSEDED` if a newer job of the client exists
        when this one would start."""
        if client_id is not None:
            with self._lock:
                prev = self._latest.get(client_id)
                if prev is None or seq >= prev[0]:
                    self._latest[client_id] = (seq, time.monotonic())
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._job, client_id, seq, fn)

    def _job(self, client_id: str | None, seq: int, fn: Callable[[], T]) -> T | Superseded:
        with self._lock:
            now = time.monotonic()
            for k in [k for k, (_, t) in self._latest.items() if now - t > self.prune_after]:
                del self._latest[k]
            newest = self._latest.get(client_id) if client_id is not None else None
        if newest is not None and newest[0] > seq:
            return SUPERSEDED
        return fn()

    @contextlib.contextmanager
    def exclusive(self) -> Iterator[None]:
        """Hold the search worker: returns once the running job has finished; queued jobs wait
        until the block is left. Synchronous (the loader thread calls it); never call it from the
        worker itself."""
        started, release = threading.Event(), threading.Event()

        def blocker() -> None:
            started.set()
            release.wait()

        fut = self._executor.submit(blocker)
        started.wait()
        try:
            yield
        finally:
            release.set()
            fut.result()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
