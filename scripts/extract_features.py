"""Extract dense DINOv3-SAT embeddings for a region into per-block fp16 chunks (resumable).

Needs a CUDA GPU (torch cu128 is the default torch group):
    uv run python -u scripts/extract_features.py vienna_pilot_inner
    ... vienna_full --boundary vienna
"""

from __future__ import annotations

import argparse
import time

from satfinder.config import load_region
from satfinder.features.extract import blocks_for_tiles, extract_blocks, features_dir, present_set
from satfinder.features.model import Backbone
from satfinder.features.schema import FeatureSchema
from satfinder.imagery.boundary import fetch_vienna_boundary, load_rings, tiles_in_polygons
from satfinder.imagery.geo import tile_range
from satfinder.imagery.wmts import tile_root


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("region")
    ap.add_argument("--boundary", choices=["vienna"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit-blocks", type=int, default=0)
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    region = load_region(a.region)
    schema = FeatureSchema(
        zoom=region.zoom, imagery_layer=region.source.layer, precision=a.precision
    )
    rng = tile_range(region.bbox, region.zoom)
    tiles = (
        rng.tiles()
        if not a.boundary
        else tiles_in_polygons(load_rings(fetch_vienna_boundary()), rng)
    )
    root = tile_root(schema.imagery_layer)
    present = present_set(
        root, region.zoom
    )  # one directory listing per column, not one stat per tile
    on_disk = [t for t in tiles if t in present]
    blocks = blocks_for_tiles(on_disk, schema.block_tiles)
    if a.limit_blocks:
        blocks = blocks[: a.limit_blocks]
    out = features_dir(schema)
    print(
        f"{region.name}: {len(on_disk)}/{len(tiles)} tiles on disk -> {len(blocks)} blocks of "
        f"{schema.block_tiles}x{schema.block_tiles} tiles; schema {schema.schema_id}\n  out={out}"
    )
    if a.dry_run:
        return
    t0 = time.perf_counter()
    bb = Backbone(schema)
    print(f"model on {bb.device} loaded in {time.perf_counter() - t0:.0f}s")
    t0 = time.perf_counter()
    n = extract_blocks(bb, blocks, batch_size=a.batch)
    print(f"done: {n} new blocks in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
