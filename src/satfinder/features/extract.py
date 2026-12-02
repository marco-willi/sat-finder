"""Dense feature extraction with context margins (OFFLINE).

Every kept *core* region (one 256 px tile) is computed from a larger *window* (default 512 px)
centred on it, so each stored patch has ≥ 128 px of real context on all sides, unlike v1 whose
non-overlapping 512 px tiles had no context across tile borders (visible as artefacts every 32
patches). ``core_px == window_px`` reproduces v1's behaviour exactly (used as a regression test).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from satfinder.config import TILE_SIZE, data_dir
from satfinder.features.model import Backbone
from satfinder.features.schema import FeatureSchema, block_of_tile, block_tile_range
from satfinder.features.store import block_inv_norms
from satfinder.imagery.geo import TileRange
from satfinder.imagery.mosaic import read_mosaic_with_mask
from satfinder.imagery.wmts import tile_root


def features_dir(schema: FeatureSchema, root: Path | None = None) -> Path:
    return (root or data_dir() / "features") / schema.schema_id


def extract_grid(
    image: np.ndarray,
    backbone: Backbone,
    *,
    compute: np.ndarray | None = None,
    batch_size: int = 8,
    on_batch=None,
) -> np.ndarray:
    """Patch features of ``image`` (H, W, 3 uint8) → ``(H//P, W//P, D)`` float16.

    The image is zero-padded by the context margin on every side (and to a whole number of core
    tiles at the bottom/right), then each core tile is run through the model inside its window.
    ``compute`` optionally selects core tiles ``(n_rows, n_cols)`` to compute; others stay zero.
    """
    s = backbone.schema
    p, core, win, m = s.patch_size, s.core_px, s.window_px, s.margin_px
    h, w = image.shape[:2]
    n_r, n_c = -(-h // core), -(-w // core)
    padded = np.zeros((n_r * core + 2 * m, n_c * core + 2 * m, 3), dtype=np.uint8)
    padded[m : m + h, m : m + w] = image
    cp, mp = core // p, m // p
    out = np.zeros((n_r * cp, n_c * cp, s.dim), dtype=np.float16)

    cells = [(r, c) for r in range(n_r) for c in range(n_c) if compute is None or compute[r, c]]
    for i in range(0, len(cells), batch_size):
        chunk = cells[i : i + batch_size]
        crops = np.stack(
            [padded[r * core : r * core + win, c * core : c * core + win] for r, c in chunk]
        )
        feats = backbone(backbone.preprocess(crops))[:, mp : mp + cp, mp : mp + cp]
        feats = feats.to("cpu").numpy().astype(np.float16)
        for (r, c), f in zip(chunk, feats, strict=True):
            out[r * cp : (r + 1) * cp, c * cp : (c + 1) * cp] = f
        if on_batch:
            on_batch(len(chunk))
    return out[: h // p, : w // p]


def block_path(schema: FeatureSchema, bx: int, by: int, root: Path | None = None) -> Path:
    return features_dir(schema, root) / f"z{schema.zoom}" / f"{bx}_{by}.npy"


def present_set(tiles: Path, zoom: int) -> set[tuple[int, int]]:
    """All tiles (x, y) on disk at ``zoom`` (one directory listing per column, no per-file stat)."""
    out: set[tuple[int, int]] = set()
    zdir = tiles / f"z{zoom}"
    if not zdir.exists():
        return out
    for col in os.scandir(zdir):
        if col.is_dir():
            x = int(col.name)
            with os.scandir(col.path) as it:
                out.update((x, int(e.name[:-4])) for e in it if e.name.endswith(".jpg"))
    return out


def context_range(s: FeatureSchema, bx: int, by: int) -> TileRange:
    """Tiles whose pixels influence block (bx, by): the block plus its context ring."""
    x0, x1, y0, y1 = block_tile_range(bx, by, s.block_tiles)
    pad_t = -(-s.margin_px // TILE_SIZE)
    return TileRange(s.zoom, x0 - pad_t, x1 + pad_t, y0 - pad_t, y1 + pad_t)


def mask_signature(present: np.ndarray) -> str:
    """Short hash of which tiles of the context range exist (changes when neighbours arrive)."""
    return hashlib.sha1(np.ascontiguousarray(present, dtype=np.uint8).tobytes()).hexdigest()[:10]


def block_signature(s: FeatureSchema, bx: int, by: int, present: set[tuple[int, int]]) -> str:
    rng = context_range(s, bx, by)
    return mask_signature(
        np.array(
            [
                [(x, y) in present for x in range(rng.x_min, rng.x_max + 1)]
                for y in range(rng.y_min, rng.y_max + 1)
            ]
        )
    )


def load_block_inputs(
    s: FeatureSchema, bx: int, by: int, tiles: Path
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Read the block's tiles plus a context ring -> ``(image, compute_mask, signature)`` or None.

    ``compute_mask`` flags the core tiles to extract: those of the block that exist on disk;
    ``signature`` identifies which tiles of the whole context range existed.
    """
    pad_t = -(-s.margin_px // TILE_SIZE)  # context tiles around the block
    image, present = read_mosaic_with_mask(tiles, context_range(s, bx, by))
    mask = np.zeros_like(present)
    inner = (slice(pad_t, pad_t + s.block_tiles),) * 2
    mask[inner] = present[inner]
    return (image, mask, mask_signature(present)) if mask.any() else None


def compute_block(
    backbone: Backbone, image: np.ndarray, mask: np.ndarray, sig: str = "", batch_size: int = 8
) -> np.ndarray:
    """Features of the block's valid tiles -> ``(block_patches, block_patches, D)`` fp16."""
    s = backbone.schema
    pad_t = -(-s.margin_px // TILE_SIZE)
    grid = extract_grid(image, backbone, compute=mask, batch_size=batch_size)
    q = pad_t * (TILE_SIZE // s.patch_size)
    block = grid[q : q + s.block_patches, q : q + s.block_patches]
    assert block.shape == (s.block_patches, s.block_patches, s.dim), block.shape
    return block


def save_block(
    s: FeatureSchema,
    bx: int,
    by: int,
    block: np.ndarray,
    mask: np.ndarray,
    seconds: float,
    sig: str = "",
    root: Path | None = None,
) -> dict:
    """Atomically write one block and return its index record."""
    pad_t = -(-s.margin_px // TILE_SIZE)
    valid = mask[pad_t : pad_t + s.block_tiles, pad_t : pad_t + s.block_tiles]
    path = block_path(s, bx, by, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, block)
    tmp.replace(path)
    inv_tmp = path.with_suffix(".invn.tmp.npy")
    np.save(inv_tmp, block_inv_norms(block))
    inv_tmp.replace(path.with_suffix(".invn.npy"))
    return {
        "bx": bx,
        "by": by,
        "sig": sig,
        "n_valid_tiles": int(valid.sum()),
        "valid": valid.flatten().astype(int).tolist(),
        "seconds": round(seconds, 3),
        "bytes": path.stat().st_size,
    }


def extract_block(
    backbone: Backbone,
    bx: int,
    by: int,
    tiles: Path,
    *,
    root: Path | None = None,
    batch_size: int = 8,
) -> dict | None:
    """Extract one storage block (``block_tiles**2`` tiles) with real neighbour context.

    Returns the index record, or ``None`` when no tile of the block is on disk. Tiles that are not
    on disk (outside the downloaded area) stay zero and are flagged invalid.
    """
    s = backbone.schema
    if s.core_px != TILE_SIZE:
        raise ValueError("block extraction requires core_px == 256 (one tile per core)")
    t0 = time.perf_counter()
    inp = load_block_inputs(s, bx, by, tiles)
    if inp is None:
        return None
    block = compute_block(backbone, *inp, batch_size=batch_size)
    return save_block(s, bx, by, block, inp[1], time.perf_counter() - t0, inp[2], root)


def blocks_for_tiles(tiles: Iterable[tuple[int, int]], block_tiles: int) -> list[tuple[int, int]]:
    """Sorted unique blocks (row-major) touched by ``tiles``."""
    return sorted({block_of_tile(x, y, block_tiles) for x, y in tiles}, key=lambda b: (b[1], b[0]))


def extract_blocks(
    backbone: Backbone,
    blocks: Iterable[tuple[int, int]],
    *,
    root: Path | None = None,
    batch_size: int = 8,
    log=print,
) -> int:
    """Extract ``blocks`` (resumable: finished blocks are skipped). Returns blocks computed.

    Tile reading of the next block and writing of the previous one overlap with GPU compute.
    """
    s = backbone.schema
    if s.core_px != TILE_SIZE:
        raise ValueError("block extraction requires core_px == 256 (one tile per core)")
    tiles = tile_root(s.imagery_layer)
    out = features_dir(s, root)
    out.mkdir(parents=True, exist_ok=True)
    (out / "schema.json").write_text(s.model_dump_json(indent=2))
    # A block is up to date if its file exists and it was extracted with the same set of existing
    # tiles in its context range (edge blocks must be recomputed once their neighbours arrive).
    recorded: dict[tuple[int, int], str] = {}
    if (out / "blocks.jsonl").exists():
        for line in (out / "blocks.jsonl").read_text().splitlines():
            r = json.loads(line)
            recorded[(r["bx"], r["by"])] = r.get("sig", "")
    present = present_set(tiles, s.zoom)
    todo = [
        b
        for b in blocks
        if not block_path(s, *b, root).exists()
        or recorded.get(b) != block_signature(s, *b, present)
    ]
    done = 0
    t0 = time.perf_counter()
    with (
        ThreadPoolExecutor(max_workers=1) as loader,
        ThreadPoolExecutor(max_workers=1) as saver,
        (out / "blocks.jsonl").open("a") as index,
    ):
        nxt = loader.submit(load_block_inputs, s, *todo[0], tiles) if todo else None
        pending = None

        def flush_pending() -> None:
            if pending is not None:
                index.write(json.dumps(pending.result()) + "\n")
                index.flush()

        for i, (bx, by) in enumerate(todo):
            inp = nxt.result()
            nxt = (
                loader.submit(load_block_inputs, s, *todo[i + 1], tiles)
                if i + 1 < len(todo)
                else None
            )
            if inp is None:
                continue
            tb = time.perf_counter()
            block = compute_block(backbone, *inp, batch_size=batch_size)
            flush_pending()
            pending = saver.submit(
                save_block,
                s,
                bx,
                by,
                block,
                inp[1],
                time.perf_counter() - tb,
                inp[2],
                root,
            )
            done += 1
            if done % 5 == 0 or i == len(todo) - 1:
                el = time.perf_counter() - t0
                log(
                    f"  [{i + 1}/{len(todo)}] block {bx},{by}: {time.perf_counter() - tb:.1f}s compute "
                    f"({el / done:.1f}s/block avg, {el:.0f}s elapsed)"
                )
        flush_pending()
    return done
