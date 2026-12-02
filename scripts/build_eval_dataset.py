"""Build evaluation sets from the City of Vienna's cadastral map (FMZK, open data, CC BY 4.0).

    uv run python scripts/build_eval_dataset.py [--config vienna] [--areas pilot donaustadt ...]

Categories and areas come from ``configs/eval/<config>.yaml``. Writes, per area, ``<data>/eval/<area>/``:
``<category>.geojson`` (filtered polygons), ``completeness.geojson`` (the area the labels are exhaustive
for), ``eval.npz`` (patch labels, object patch sets, train/test and completeness masks) and
``meta.json`` (provenance, counts). Raw WFS responses are cached in ``<data>/eval/raw/<area>``.
The completeness mask needs the raw feature store (extracted tiles = inside the city boundary).
Attribution: "Datenquelle: Stadt Wien – data.wien.gv.at".
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from satfinder.config import BBox, data_dir
from satfinder.eval.bench import raw_store_dir
from satfinder.eval.datasets import (
    EvalConfig,
    EvalSet,
    PatchGrid,
    geographic_split,
    labels_from_fraction,
    load_eval_config,
    object_patches,
    rasterize_fraction,
)
from satfinder.features.store import FeatureStore
from satfinder.imagery.geo import global_px_to_lonlat, lonlat_to_global_px, tile_range

WFS = (
    "https://data.wien.gv.at/daten/geo?service=WFS&request=GetFeature&version=1.1.0"
    "&typeName=ogdwien:{layer}&srsName=EPSG:4326&outputFormat=json&bbox={bbox}&maxFeatures={n}"
)
INDOOR_OVERLAP = 0.5  # drop pools with more than this share under building footprints


def fetch(layer: str, bbox: str, raw: Path, n: int = 300_000) -> dict:
    path = raw / f"{layer}.geojson"
    if not path.exists():
        print(f"downloading {layer} ...", flush=True)
        raw.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(WFS.format(layer=layer, bbox=bbox, n=n), timeout=600) as r:
            path.write_bytes(r.read())
    return json.loads(path.read_text())


def polygons(feature: dict) -> list[list[list[tuple[float, float]]]]:
    g = feature["geometry"]
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    return [[[(p[0], p[1]) for p in ring] for ring in poly] for poly in polys]


def building_overlap(pool_poly, retries: int = 3) -> float:
    """Share of one pool polygon lying under building footprints (queried per pool, local raster)."""
    ring = np.asarray(pool_poly[0])
    bbox = f"{ring[:, 0].min() - 2e-5},{ring[:, 1].min() - 2e-5},{ring[:, 0].max() + 2e-5},{ring[:, 1].max() + 2e-5},EPSG:4326"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(
                WFS.format(layer="FMZKGEBOGD", bbox=bbox, n=200), timeout=120
            ) as r:
                feats = json.load(r)["features"]
            break
        except Exception:
            time.sleep(1 + attempt)
    else:
        return 0.0
    g = np.array([lonlat_to_global_px(lo, la, 18) for lo, la in ring])
    x0, y0 = g.min(axis=0)
    scale = 4.0  # 0.1 m per sample at z18
    shape = (int((g[:, 1].max() - y0) * scale) + 3, int((g[:, 0].max() - x0) * scale) + 3)

    def px(r) -> np.ndarray:
        a = np.array([lonlat_to_global_px(lo, la, 18) for lo, la in r])
        return np.round((a - [x0, y0]) * scale).astype(np.int32)

    pool = np.zeros(shape, np.uint8)
    cv2.fillPoly(pool, [px(ring)], 1)
    bld = np.zeros(shape, np.uint8)
    for f in feats:
        for poly in polygons(f):
            cv2.fillPoly(bld, [px(poly[0])], 1)
    area = int(pool.sum())
    return float((pool & bld).sum() / area) if area else 0.0


def completeness(grid: PatchGrid, store: FeatureStore) -> np.ndarray:
    """``(h, w)`` bool: patches on extracted tiles (the FMZK covers the city; tiles outside its
    boundary were not extracted, so neither labels nor features exist there)."""
    tp, t = 16, store.schema.block_tiles  # patches per tile edge, tiles per block edge
    out = np.zeros((grid.h, grid.w), bool)
    tx0, ty0 = grid.px0 // tp, grid.py0 // tp
    for j in range(grid.h // tp):
        for i in range(grid.w // tp):
            tx, ty = tx0 + i, ty0 + j
            b = (tx // t, ty // t)
            if b in store._index and store.valid_tiles(*b)[ty % t, tx % t]:
                out[j * tp : (j + 1) * tp, i * tp : (i + 1) * tp] = True
    return out


def area_geojson(grid: PatchGrid, complete: np.ndarray) -> dict:
    """The completeness mask as polygons (one rectangle per run of complete patches in a row of tiles)."""
    feats, tp = [], 16
    for j in range(0, grid.h, tp):
        row = complete[j]
        i = 0
        while i < grid.w:
            if not row[i]:
                i += 1
                continue
            k = i
            while k < grid.w and row[k]:
                k += 1
            x0, x1 = (grid.px0 + i) * 16, (grid.px0 + k) * 16
            y0, y1 = (grid.py0 + j) * 16, (grid.py0 + j + tp) * 16
            ring = [global_px_to_lonlat(x, y, grid.zoom) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]  # fmt: skip
            feats.append({"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}})  # fmt: skip
            i = k
    return {"type": "FeatureCollection", "features": feats}


def build_area(name: str, bbox: BBox, cfg: EvalConfig, store: FeatureStore, zoom: int = 18) -> None:
    rng = tile_range(bbox, zoom)
    grid = PatchGrid(rng.x_min * 16, rng.y_min * 16, rng.n_x * 16, rng.n_y * 16, zoom)
    out, raw = data_dir() / "eval" / name, data_dir() / "eval" / "raw" / name
    out.mkdir(parents=True, exist_ok=True)
    wfs_bbox = f"{bbox.min_lon},{bbox.min_lat},{bbox.max_lon},{bbox.max_lat},EPSG:4326"
    complete = completeness(grid, store)
    print(f"[{name}] grid {grid.w}x{grid.h} patches, {complete.mean():.1%} complete", flush=True)
    pos_thr, neg_thr = cfg.thresholds["positive"], cfg.thresholds["negative"]

    cache: dict[str, dict] = {}
    labels, objects, meta = {}, {}, {}
    for cat, spec in cfg.categories.items():
        if spec.layer not in cache:
            cache[spec.layer] = fetch(spec.layer, wfs_bbox, raw)
        feats = [f for f in cache[spec.layer]["features"] if f["properties"].get("LAYER") in spec.classes]  # fmt: skip
        polys = [p for f in feats for p in polygons(f)]
        dropped = 0
        if spec.drop_indoor:  # indoor pools are not visible from above
            with ThreadPoolExecutor(6) as ex:
                ov = list(ex.map(building_overlap, polys))
            keep = [p for p, o in zip(polys, ov, strict=True) if o <= INDOOR_OVERLAP]
            dropped = len(polys) - len(keep)
            polys = keep
        frac = rasterize_fraction(polys, grid)
        lab = labels_from_fraction(frac, pos_thr, neg_thr)
        lab[~complete] = -1
        flat_complete = complete.ravel()
        objs = [o for p in polys if len(o := object_patches(p, grid)) and flat_complete[o].all()]
        labels[cat], objects[cat] = lab, objs
        (out / f"{cat}.geojson").write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"category": cat},
                            "geometry": {"type": "Polygon", "coordinates": p},
                        }
                        for p in polys
                    ],
                }
            )
        )
        meta[cat] = {
            "layer": spec.layer,
            "fmzk_classes": spec.classes,
            "kind": spec.kind,
            "evaluate": spec.evaluate,
            "polygons": len(polys),
            "dropped_indoor": dropped,
            "objects_with_patches": len(objs),
            "positive_patches": int((lab == 1).sum()),
            "ignored_patches": int((lab == -1).sum() - (~complete).sum()),
            "area_km2": float(frac[complete].sum() * (16 * 0.398) ** 2 / 1e6),
        }
        print(f"[{name}] {cat}: {len(polys)} polygons, {meta[cat]['positive_patches']} positive patches", flush=True)  # fmt: skip

    train, test = geographic_split(grid, cfg.split["test_fraction"], int(cfg.split["gutter"]))
    es = EvalSet(grid, labels, objects, train & complete, test & complete, complete,
                 {c: s.kind for c, s in cfg.categories.items()})  # fmt: skip
    es.validate()
    es.save(out / "eval.npz")
    (out / "completeness.geojson").write_text(json.dumps(area_geojson(grid, complete)))
    for cat in es.categories:
        meta[cat]["objects_train"] = len(es.split_objects(cat, "train"))
        meta[cat]["objects_test"] = len(es.split_objects(cat, "test"))
        meta[cat]["pos_patches_train"] = int((labels[cat][es.train] == 1).sum())
        meta[cat]["pos_patches_test"] = int((labels[cat][es.test] == 1).sum())
    (out / "meta.json").write_text(
        json.dumps(
            {
                "source": "Stadt Wien, Flächenmehrzweckkarte (FMZK), OGD, CC BY 4.0 - Datenquelle: Stadt Wien – data.wien.gv.at",
                "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "area": name,
                "bbox": bbox.model_dump(),
                "grid": [grid.px0, grid.py0, grid.w, grid.h, grid.zoom],
                "complete_share": float(complete.mean()),
                "thresholds": cfg.thresholds,
                "split": f"west = train, east = test ({cfg.split}); restricted to the completeness mask",
                "raw_store": store.schema.schema_id,
                "categories": meta,
            },
            indent=1,
        )
    )
    print("wrote", out, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="vienna", help="configs/eval/<config>.yaml")
    ap.add_argument("--areas", nargs="*", help="areas to build (default: all in the config)")
    a = ap.parse_args()
    cfg = load_eval_config(a.config)
    store = FeatureStore(raw_store_dir())
    for name in a.areas or list(cfg.areas):
        if name not in cfg.areas:
            raise SystemExit(f"unknown area {name!r}; config has {list(cfg.areas)}")
        build_area(name, cfg.areas[name].bbox, cfg, store)


if __name__ == "__main__":
    main()
