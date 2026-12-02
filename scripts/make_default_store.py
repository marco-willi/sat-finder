"""Write the default store: a block subset of the deploy store (option 2, design publish_demo.md §3).

    uv run python scripts/make_default_store.py --around 48.2075 16.37 --n 12
    uv run python scripts/make_default_store.py --bbox 48.20 16.36 48.215 16.385
    uv run python scripts/make_default_store.py --blocks 17861,11360 17862,11360
    uv run python scripts/make_default_store.py --deploy   # the default_blocks of configs/deploy.yaml

Source: ``<data>/features/<store>`` (default: deploy.yaml ``store``). Output:
``<data>/default/<schema_id>__default/``. It copies the store-level files (``schema.json``,
``codec.json``, ``codec_state.npz``, ``center.json`` / ``center.npy`` when present), the
``blocks.jsonl`` lines of the kept blocks, and for each kept block exactly
``z{zoom}/<bx>_<by>.npy`` (the ``data`` payload) and ``z{zoom}/<bx>_<by>.{scale,norm,invn}.npy`` where
present. No prefix glob: ``1_2*`` would also match ``1_23.npy``.

Then it checks that the copy opens, has the source's schema id, byte-identical codec files and the
same scores on its blocks, and runs one search on it. It refuses an empty block list. It prints the
size and the ``default_store`` / ``default_blocks`` lines for ``configs/deploy.yaml``.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from satfinder.config import data_dir
from satfinder.features.codec_store import open_store
from satfinder.features.store import FeatureStore
from satfinder.imagery.geo import lonlat_to_global_px

STORE_FILES = ("schema.json", "codec.json", "codec_state.npz", "center.json", "center.npy")
CODEC_FILES = ("codec.json", "codec_state.npz")
BLOCK_SUFFIXES = ("", ".scale", ".norm", ".invn")  # <bx>_<by><suffix>.npy


def block_px(store: FeatureStore) -> int:
    return store.n * store.schema.patch_size


def blocks_in_bbox(
    store: FeatureStore, min_lat: float, min_lon: float, max_lat: float, max_lon: float
) -> list[tuple[int, int]]:
    """Blocks of the store that overlap a lat/lon box."""
    z, bp = store.schema.zoom, block_px(store)
    x0, y0 = lonlat_to_global_px(min_lon, max_lat, z)
    x1, y1 = lonlat_to_global_px(max_lon, min_lat, z)
    return [
        b
        for b in store.block_ids()
        if b[0] * bp < x1 and (b[0] + 1) * bp > x0 and b[1] * bp < y1 and (b[1] + 1) * bp > y0
    ]


def blocks_around(store: FeatureStore, lat: float, lon: float, n: int) -> list[tuple[int, int]]:
    """The ``n`` blocks of the store whose centres are nearest to a point."""
    bp = block_px(store)
    gx, gy = lonlat_to_global_px(lon, lat, store.schema.zoom)
    dist = {
        b: math.hypot((b[0] + 0.5) * bp - gx, (b[1] + 0.5) * bp - gy) for b in store.block_ids()
    }
    return sorted(sorted(dist, key=lambda b: dist[b])[:n])


def make_default_store(src: Path, blocks: list[tuple[int, int]], out_root: Path) -> Path:
    """Copy the store-level files and exactly the listed blocks; returns the new directory."""
    if not blocks:
        raise SystemExit("no blocks selected: refusing to write an empty default store")
    store = open_store(src)
    have = set(store.block_ids())
    missing = sorted(set(blocks) - have)
    if missing:
        raise SystemExit(f"blocks not in {src.name}: {missing}")
    keep = set(blocks)
    dst = out_root / f"{store.schema.schema_id}__default"
    if dst.exists():
        shutil.rmtree(dst)
    zdir = dst / f"z{store.schema.zoom}"
    zdir.mkdir(parents=True)
    for name in STORE_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    lines = []
    for line in (src / "blocks.jsonl").read_text().splitlines():
        r = json.loads(line)
        if (r["bx"], r["by"]) in keep:
            lines.append(line)
    (dst / "blocks.jsonl").write_text("\n".join(lines) + "\n")
    szdir = src / f"z{store.schema.zoom}"
    for bx, by in sorted(keep):
        copied = 0
        for suffix in BLOCK_SUFFIXES:
            f = szdir / f"{bx}_{by}{suffix}.npy"
            if f.exists():
                shutil.copy2(f, zdir / f.name)
                copied += suffix == ""
        if not copied:
            raise SystemExit(f"block {bx}_{by} has no data payload in {szdir}")
    return dst


def verify(src: Path, dst: Path, blocks: list[tuple[int, int]]) -> FeatureStore:
    """The copy opens, keeps the schema id and codec, scores its blocks like the source, and searches."""
    a, b = open_store(src), open_store(dst)
    if b.schema.schema_id != a.schema.schema_id:
        raise SystemExit(f"schema id changed: {a.schema.schema_id} -> {b.schema.schema_id}")
    for name in CODEC_FILES:
        if (src / name).exists() and not filecmp.cmp(src / name, dst / name, shallow=False):
            raise SystemExit(f"{name} differs from the source")
    if sorted(b.block_ids()) != sorted(blocks):
        raise SystemExit("the copy does not hold exactly the selected blocks")
    rng = np.random.default_rng(0)
    px, py = b.sample_patches(256, rng)
    feats, ok, inv = b.gather(px, py)
    if not ok.any():
        raise SystemExit("no valid patch in the default store")
    q = b.unit_vectors(feats[ok][:1], inv[ok][:1])[0]
    for blk in blocks:
        da, db = a.block_dots(*blk, q[:, None]), b.block_dots(*blk, q[:, None])
        if not np.array_equal(da, db):
            raise SystemExit(f"block {blk}: scores differ from the source")
    from satfinder.retrieval.prototypes import CosineScorer
    from satfinder.retrieval.scan import scan_store

    hits, _ = scan_store(b, CosineScorer(q), 0.5)
    print(f"search on the default store: {len(hits)} patches above 0.5")
    return b


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--blocks", nargs="+", help="block ids bx,by")
    g.add_argument(
        "--bbox", type=float, nargs=4, metavar=("MIN_LAT", "MIN_LON", "MAX_LAT", "MAX_LON")
    )
    g.add_argument("--around", type=float, nargs=2, metavar=("LAT", "LON"))
    g.add_argument(
        "--deploy", action="store_true", help="the default_blocks of configs/deploy.yaml"
    )
    ap.add_argument("--n", type=int, default=12, help="with --around: number of blocks")
    ap.add_argument("--features", help="source store directory name (default: deploy.yaml store)")
    ap.add_argument("--out", type=Path, help="output root (default: <data>/default)")
    a = ap.parse_args(argv)

    from satfinder.deploy import load_deploy

    src = data_dir() / "features" / (a.features or load_deploy().store)
    store = open_store(src)
    if a.deploy:
        blocks = [tuple(b) for b in load_deploy().default_blocks or []]
    elif a.blocks:
        blocks = [tuple(int(v) for v in s.split(",")) for s in a.blocks]
    elif a.bbox:
        blocks = blocks_in_bbox(store, *a.bbox)
    else:
        blocks = blocks_around(store, a.around[0], a.around[1], a.n)
    dst = make_default_store(src, blocks, a.out or data_dir() / "default")  # type: ignore[arg-type]
    verify(src, dst, blocks)  # type: ignore[arg-type]
    size = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
    print(f"wrote {dst} ({len(blocks)} blocks, {size / 1e6:.1f} MB)")
    print("configs/deploy.yaml:")
    print(f"default_store: {dst.name}")
    print(f"default_blocks: {json.dumps([list(b) for b in sorted(blocks)])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
