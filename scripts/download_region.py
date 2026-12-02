"""Download the WMTS tiles of a region (resumable) and write its manifest.

    uv run python scripts/download_region.py vienna_central_v1
    uv run python scripts/download_region.py vienna_full --boundary vienna --dry-run
    uv run python scripts/download_region.py vienna_full --boundary vienna --rps 20 --workers 8

Tiles go to ``<data>/tiles/<layer>/z<zoom>/<x>/<y>.jpg`` (shared between regions), the manifest to
``<data>/regions/<region>/manifest.json``. Attribution: "Datenquelle: Stadt Wien – data.wien.gv.at".
"""

from __future__ import annotations

import argparse
import datetime as dt

from satfinder.config import load_region
from satfinder.imagery.boundary import fetch_vienna_boundary, load_rings, tiles_in_polygons
from satfinder.imagery.geo import gsd_m_per_px, tile_range
from satfinder.imagery.wmts import download_tiles, tile_path, tile_root, write_json

AVG_TILE_KB = 17  # measured: 644 tiles = 11 MB


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("region")
    ap.add_argument("--boundary", choices=["vienna"], help="only tiles intersecting this boundary")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rps", type=float, default=20.0, help="max requests/second (0 = unlimited)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tiles (testing)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    region = load_region(a.region)
    rng = tile_range(region.bbox, region.zoom)
    tiles = rng.tiles()
    if a.boundary:
        tiles = tiles_in_polygons(load_rings(fetch_vienna_boundary()), rng)
    if a.limit:
        tiles = tiles[: a.limit]
    root = tile_root(region.source.layer)
    have = sum(tile_path(root, region.zoom, x, y).exists() for x, y in tiles)
    lat_c = (region.bbox.min_lat + region.bbox.max_lat) / 2
    print(
        f"{region.name}: z{region.zoom} layer={region.source.layer} range={rng.n_x}x{rng.n_y}={rng.n_tiles} "
        f"tiles, to fetch={len(tiles)} (already on disk: {have}), ≈{len(tiles) * AVG_TILE_KB / 1e6:.2f} GB, "
        f"GSD≈{gsd_m_per_px(lat_c, region.zoom):.3f} m/px, root={root}"
    )
    if a.dry_run:
        return

    stats = download_tiles(
        region.source.url_template, region.zoom, tiles, root, workers=a.workers, max_rps=a.rps
    )
    print("done:", stats.summary())
    out = region.data_path()
    write_json(
        out / "manifest.json",
        {
            "region": region.name,
            "layer": region.source.layer,
            "zoom": region.zoom,
            "crs": "EPSG:3857",
            "url_template": region.source.url_template,
            "attribution": region.attribution,
            "bbox": region.bbox.model_dump(),
            "tile_range": {
                "x_min": rng.x_min,
                "x_max": rng.x_max,
                "y_min": rng.y_min,
                "y_max": rng.y_max,
            },
            "shape_px": list(rng.shape_px),
            "gsd_m_per_px_at_center": gsd_m_per_px(lat_c, region.zoom),
            "boundary": a.boundary,
            "n_tiles_requested": len(tiles),
            "stats": dict(stats.counts),
            "downloaded_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        },
    )
    if stats.failures:
        write_json(out / "failures.json", stats.failures)
        print(f"{len(stats.failures)} missing/failed tiles recorded in {out / 'failures.json'}")
    if stats["failed"]:
        raise SystemExit(f"{stats['failed']} tiles failed; re-run to retry")


if __name__ == "__main__":
    main()
