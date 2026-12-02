"""Benchmark sequential and random (mmap) read speed of a directory.

Mimics how embeddings are read: a big float16 (N, 1024) array, scanned sequentially in chunks
(search) and gathered by random row indices (reranking / candidate crops).

    uv run python scripts/bench_io.py /workspace/data --gb 2
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np


def _evict(path: Path) -> None:
    """Drop the file from the page cache (best effort) so reads hit the disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def bench(directory: Path, gb: float, dim: int = 1024) -> dict[str, float]:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "_bench_io.f16"
    n = int(gb * 1024**3 / (dim * 2))
    rng = np.random.default_rng(0)

    t0 = time.perf_counter()
    with open(path, "wb") as f:
        block = 200_000
        for start in range(0, n, block):
            m = min(block, n - start)
            f.write(rng.standard_normal((m, dim), dtype=np.float32).astype(np.float16).tobytes())
        f.flush()
        os.fsync(f.fileno())
    write_s = time.perf_counter() - t0
    size_gb = path.stat().st_size / 1024**3

    out = {"size_gb": size_gb, "write_MBps": size_gb * 1024 / write_s}
    try:
        _evict(path)
        arr = np.memmap(path, dtype=np.float16, mode="r", shape=(n, dim))

        t0 = time.perf_counter()
        acc = 0.0
        for start in range(0, n, 100_000):
            acc += float(arr[start : start + 100_000, :8].sum())  # touch every page of the chunk
            arr[start : start + 100_000].max()
        seq_s = time.perf_counter() - t0
        out["seq_read_MBps"] = size_gb * 1024 / seq_s

        _evict(path)
        idx = rng.integers(0, n, size=20_000)
        t0 = time.perf_counter()
        s = 0.0
        for i in idx:
            s += float(arr[i, 0])
        rand_s = time.perf_counter() - t0
        out["random_row_reads_per_s"] = len(idx) / rand_s
        del arr, acc, s
    finally:
        path.unlink(missing_ok=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--gb", type=float, default=2.0)
    a = ap.parse_args()
    res = bench(a.directory, a.gb)
    print(f"{a.directory}: " + ", ".join(f"{k}={v:,.1f}" for k, v in res.items()))
