"""SearchGate: one city-wide job at a time, superseded queued jobs skipped, exclusive() for the swap."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from satfinder.app.search_gate import SUPERSEDED, SearchGate


@pytest.fixture()
def gate():
    g = SearchGate()
    yield g
    g.shutdown()


def blocker(gate: SearchGate, release: threading.Event, started: threading.Event):
    def fn():
        started.set()
        release.wait(5)
        return "first"

    return fn


def test_one_job_at_a_time(gate) -> None:
    spans: list[tuple[float, float]] = []

    def job():
        t0 = time.perf_counter()
        time.sleep(0.03)
        spans.append((t0, time.perf_counter()))
        return len(spans)

    async def main():
        return await asyncio.gather(*(gate.run(f"c{i}", 0, job) for i in range(4)))

    out = asyncio.run(main())
    assert sorted(out) == [1, 2, 3, 4]
    spans.sort()
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))  # no overlap


def test_superseded_queued_job_is_skipped_running_job_finishes(gate) -> None:
    release, started = threading.Event(), threading.Event()
    called: list[int] = []

    async def main():
        first = asyncio.create_task(gate.run("tab", 1, blocker(gate, release, started)))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
        queued = asyncio.create_task(gate.run("tab", 2, lambda: called.append(2) or "second"))
        await asyncio.sleep(0.02)
        newest = asyncio.create_task(gate.run("tab", 3, lambda: called.append(3) or "third"))
        await asyncio.sleep(0.02)
        release.set()
        return await first, await queued, await newest

    first, queued, newest = asyncio.run(main())
    assert first == "first"  # the running job was not interrupted by seq 2 and 3
    assert queued is SUPERSEDED and newest == "third" and called == [3]


def test_clients_never_skip_each_other_and_none_is_never_skipped(gate) -> None:
    release, started = threading.Event(), threading.Event()

    async def main():
        first = asyncio.create_task(gate.run("a", 5, blocker(gate, release, started)))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 5)
        b1 = asyncio.create_task(gate.run("b", 1, lambda: "b1"))
        n1 = asyncio.create_task(gate.run(None, 0, lambda: "n1"))
        n2 = asyncio.create_task(gate.run(None, 0, lambda: "n2"))
        a9 = asyncio.create_task(gate.run("a", 9, lambda: "a9"))
        await asyncio.sleep(0.02)
        release.set()
        return await asyncio.gather(first, b1, n1, n2, a9)

    assert asyncio.run(main()) == ["first", "b1", "n1", "n2", "a9"]


def test_old_latest_entries_are_pruned() -> None:
    gate = SearchGate(prune_after=0.01)
    try:
        asyncio.run(gate.run("old", 1, lambda: None))
        time.sleep(0.03)
        asyncio.run(gate.run("new", 1, lambda: None))
        assert gate.latest == {"new": 1}
    finally:
        gate.shutdown()


def test_exclusive_waits_for_the_running_job_and_holds_the_queue(gate) -> None:
    release, started = threading.Event(), threading.Event()
    order: list[str] = []

    async def main():
        loop = asyncio.get_running_loop()

        def first():
            started.set()
            release.wait(5)
            order.append("job")

        running = asyncio.create_task(gate.run("a", 0, first))
        await loop.run_in_executor(None, started.wait, 5)

        def swap():
            with gate.exclusive():
                order.append("swap-start")
                time.sleep(0.05)
                order.append("swap-end")

        swapper = loop.run_in_executor(None, swap)
        await asyncio.sleep(0.02)
        assert order == []  # exclusive() is still waiting for the running job
        release.set()
        await asyncio.sleep(0.02)  # the swap now holds the worker
        queued = asyncio.create_task(gate.run("b", 0, lambda: order.append("queued")))
        await swapper
        await running
        await queued

    asyncio.run(main())
    assert order == ["job", "swap-start", "swap-end", "queued"]
