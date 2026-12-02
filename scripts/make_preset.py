"""Check an exported session and write it as a preset class (design publish_demo.md item 41).

    uv run python scripts/make_preset.py <exported.json> --name pools --caption "Try it: find pools" \\
        --box x0 y0 x1 y1 [--category swimming_pool] [--labels <geojson>] [--features <schema_id>]
    uv run python scripts/make_preset.py <exported.json> --name solar_panels \\
        --caption "Try it: find solar panels" --box x0 y0 x1 y1 --no-truth

The session is labelled by hand in the viewer and exported. This script refuses it unless

* its labels fit the served store as they are (``check_compatibility`` returns ``ok``);
* it has at least 2 "Like this" and 2 "Not this" labels;
* the showcase box (global px) lies inside one of the evaluation areas (``configs/eval/vienna.yaml``);
* with option 2 (``default_store`` in deploy.yaml), the box and every label lie inside
  ``default_blocks``;
* the showcase is accurate (G1): of the first 12 gallery cards that lie inside *any* evaluation area,
  at least 8 overlap a polygon of that area's labels for the category (FMZK; ``--labels`` overrides
  the files). The showcase searches the whole city, so a single area (~3 % of Vienna) would hold too
  few cards to judge; the four areas are where the truth is known. With option 2 this runs on the
  default store and on the full store.

``--no-truth`` is for a class without FMZK labels (e.g. solar panels): it skips the evaluation-area and
accuracy checks, requires at least 12 results on each store instead, and writes a contact sheet of the
first 12 cards per store (``logs/presets/<name>_<store>.png``, from the local tiles) to check by eye.

It writes ``configs/presets/<name>.json`` and exits 0, or prints every failure and exits 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from satfinder.annotations.models import Box, Session
from satfinder.annotations.sessions import SessionMismatchError, check_compatibility, import_session
from satfinder.app.presets import Preset, PresetRegistry, Showcase, write_preset
from satfinder.app.variant import Variant, variant_name
from satfinder.config import REPO_ROOT, data_dir
from satfinder.features.store import FeatureStore
from satfinder.imagery.geo import lonlat_to_global_px

CARDS = 12  # gallery cards the showcase check looks at
MIN_HITS = 8  # of them that must overlap a labelled object

Polygon = list[tuple[float, float]]  # outer ring in global px


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    area: str | None = None
    checks: dict[str, dict] = field(default_factory=dict)  # store label -> {cards, hits}

    @property
    def ok(self) -> bool:
        return not self.failures


# --- geometry ---------------------------------------------------------------------------------------
def area_boxes_px(zoom: int, config: str = "vienna") -> dict[str, Box]:
    """Evaluation areas of ``configs/eval/<config>.yaml`` as global-px boxes."""
    from satfinder.eval.datasets import load_eval_config

    out = {}
    for name, a in load_eval_config(config).areas.items():
        b = a.bbox
        x0, y0 = lonlat_to_global_px(b.min_lon, b.max_lat, zoom)
        x1, y1 = lonlat_to_global_px(b.max_lon, b.min_lat, zoom)
        out[name] = (x0, y0, x1, y1)
    return out


def inside(inner: Box, outer: Box) -> bool:
    x0, y0, x1, y1 = inner
    return (
        outer[0] <= min(x0, x1)
        and max(x0, x1) <= outer[2]
        and outer[1] <= min(y0, y1)
        and max(y0, y1) <= outer[3]
    )


def read_polygons(path: Path, zoom: int) -> list[Polygon]:
    """Outer rings of every (Multi)Polygon in a GeoJSON file, in global px."""
    polys: list[Polygon] = []
    for f in json.loads(Path(path).read_text())["features"]:
        g = f["geometry"]
        parts = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for rings in parts:
            polys.append([lonlat_to_global_px(lon, lat, zoom) for lon, lat in rings[0]])
    return polys


def _point_in(poly: Polygon, x: float, y: float) -> bool:
    hit, j = False, len(poly) - 1
    for i in range(len(poly)):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            hit = not hit
        j = i
    return hit


def overlaps(box: Box, poly: Polygon) -> bool:
    """Does an axis-aligned box overlap a polygon? (a vertex of one inside the other, or the centre)"""
    x0, y0, x1, y1 = box
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
        return False
    if any(x0 <= px <= x1 and y0 <= py <= y1 for px, py in poly):
        return True
    corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2)]
    return any(_point_in(poly, cx, cy) for cx, cy in corners)


def in_blocks(box: Box, blocks: set[tuple[int, int]], block_px: float) -> bool:
    """Every block the box touches is one of ``blocks``."""
    x0, y0, x1, y1 = box
    for by in range(int(min(y0, y1) // block_px), int(max(y0, y1) // block_px) + 1):
        for bx in range(int(min(x0, x1) // block_px), int(max(x0, x1) // block_px) + 1):
            if (bx, by) not in blocks:
                return False
    return True


# --- checks -----------------------------------------------------------------------------------------
def showcase_hits(
    variant: Variant, preset: Preset, areas: dict[str, Box], polygons: dict[str, list[Polygon]]
) -> dict[str, int]:
    """Train the preset on ``variant``, run the showcase round, and score the first ``CARDS`` cards
    that lie inside an evaluation area against that area's labels."""
    reg = PresetRegistry([preset])
    reg.on_ready(variant)
    res = reg.discover(preset.name, variant)
    scored = []
    for c in res.candidates:
        a = next(
            (a for a, b in areas.items() if b[0] <= c.cx <= b[2] and b[1] <= c.cy <= b[3]), None
        )
        if a is not None:
            scored.append(any(overlaps(c.box, p) for p in polygons[a]))
    cards = scored[:CARDS]
    return {"cards": len(cards), "hits": sum(cards), "candidates": len(res.candidates)}


def showcase_boxes(variant: Variant, preset: Preset) -> list[Box]:
    """Train the preset on ``variant`` and return the boxes of the showcase round, best first."""
    reg = PresetRegistry([preset])
    reg.on_ready(variant)
    return [tuple(c.box) for c in reg.discover(preset.name, variant).candidates]  # type: ignore[misc]


def contact_sheet(boxes: list[Box], layer: str, zoom: int, out: Path, size: int = 192) -> Path:
    """The first ``CARDS`` boxes cut from the local tiles (``<data>/tiles/<layer>``), 4 per row."""
    from PIL import Image, ImageDraw

    from satfinder.imagery.wmts import tile_path, tile_root

    root, T = tile_root(layer), 256
    boxes = boxes[:CARDS]
    sheet = Image.new("RGB", (4 * size, max(1, -(-len(boxes) // 4)) * size), "black")
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        half = max(x1 - x0, y1 - y0, 96) / 2 + 32  # the box plus a margin, at least 160 px
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        X0, Y0, X1, Y1 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
        crop = Image.new("RGB", (X1 - X0, Y1 - Y0), "gray")
        for ty in range(Y0 // T, (Y1 - 1) // T + 1):
            for tx in range(X0 // T, (X1 - 1) // T + 1):
                f = tile_path(root, zoom, tx, ty)
                if f.exists():
                    crop.paste(Image.open(f).convert("RGB"), (tx * T - X0, ty * T - Y0))
        ImageDraw.Draw(crop).rectangle(
            [x0 - X0, y0 - Y0, x1 - X0, y1 - Y0], outline="yellow", width=2
        )
        sheet.paste(crop.resize((size, size)), ((i % 4) * size, (i // 4) * size))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def check_preset(
    session: Session,
    *,
    name: str,
    caption: str,
    box: Box,
    stores: dict[str, FeatureStore],
    areas: dict[str, Box],
    polygons: list[Polygon] | None,
    labels_for_area=None,
    default_blocks: list[tuple[int, int]] | None = None,
    truth: bool = True,
) -> tuple[Report, Preset | None]:
    """All checks of the module docstring. ``stores``: label -> store (first = the full store);
    ``labels_for_area(area) -> polygons`` gives each area's truth when ``polygons`` is None (one
    list for every area otherwise). ``truth=False``: no area and accuracy checks; each check holds
    the ``boxes`` of the showcase round instead."""
    rep = Report()
    full = next(iter(stores.values()))
    try:
        s, status = check_compatibility(session, full.schema)
        if status != "ok":
            rep.failures.append(
                f"session was made on {session.schema_id}, not on the served store "
                f"{full.schema.schema_id}: label it again on the frozen store"
            )
    except SessionMismatchError as e:
        rep.failures.append(str(e))
        s = session
    n_pos = sum(a.label == "pos" for a in s.annotations)
    n_neg = sum(a.label == "neg" for a in s.annotations)
    if n_pos < 2 or n_neg < 2:
        rep.failures.append(f"needs >= 2 Like and >= 2 Not labels (has {n_pos} / {n_neg})")
    area = next((a for a, b in areas.items() if inside(box, b)), None)
    rep.area = area
    if area is None and truth:
        rep.failures.append(
            f"showcase box {box} lies in none of the evaluation areas {sorted(areas)}"
        )
    if default_blocks is not None:
        bp = full.n * full.schema.patch_size
        blocks = {tuple(b) for b in default_blocks}
        if not in_blocks(box, blocks, bp):  # type: ignore[arg-type]
            rep.failures.append("showcase box is not inside default_blocks")
        out = [i for i, a in enumerate(s.annotations, 1) if not in_blocks(a.box, blocks, bp)]  # type: ignore[arg-type]
        if out:
            rep.failures.append(f"labels {out} lie outside default_blocks")
    if rep.failures:
        return rep, None
    preset = Preset(name, s, Showcase(box=box, caption=caption))
    if not truth:
        for label, store in stores.items():
            found = showcase_boxes(Variant.of(variant_name(store), store), preset)
            rep.checks[label] = {"candidates": len(found), "boxes": found[:CARDS]}
            if len(found) < CARDS:
                rep.failures.append(
                    f"{label}: only {len(found)} results (the showcase shows {CARDS})"
                )
        return rep, (preset if rep.ok else None)
    polys = {a: polygons if polygons is not None else labels_for_area(a) for a in areas}
    for label, store in stores.items():
        v = Variant.of(variant_name(store), store)
        r = showcase_hits(v, preset, areas, polys)
        rep.checks[label] = r
        if r["hits"] < MIN_HITS:
            rep.failures.append(
                f"{label}: only {r['hits']} of the first {r['cards']} cards in the evaluation "
                f"areas overlap a labelled object (need {MIN_HITS} of {CARDS})"
            )
    return rep, (preset if rep.ok else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("session", type=Path, help="exported session (viewer: Export)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--box", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--category", default="swimming_pool", help="FMZK category of the eval sets")
    ap.add_argument("--labels", type=Path, help="GeoJSON of true objects (default: eval area file)")
    ap.add_argument(
        "--no-truth",
        action="store_true",
        help="no FMZK labels: skip accuracy, write contact sheets",
    )
    ap.add_argument("--features", help="store directory name (default: deploy.yaml store)")
    ap.add_argument("--eval-config", default="vienna")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "configs" / "presets")
    a = ap.parse_args(argv)

    from satfinder.deploy import load_deploy
    from satfinder.features.codec_store import open_store

    cfg = load_deploy()
    sid = a.features or cfg.store
    stores = {"full store": open_store(data_dir() / "features" / sid)}
    if cfg.option2:
        assert cfg.default_store is not None
        stores["default store"] = open_store(data_dir() / "default" / cfg.default_store)
    zoom = stores["full store"].schema.zoom
    session = import_session(json.loads(a.session.read_text()))

    def labels_for_area(area: str) -> list[Polygon]:
        return read_polygons(data_dir() / "eval" / area / f"{a.category}.geojson", zoom)

    rep, preset = check_preset(
        session,
        name=a.name,
        caption=a.caption,
        box=tuple(a.box),  # type: ignore[arg-type]
        stores=stores,
        areas=area_boxes_px(zoom, a.eval_config),
        polygons=read_polygons(a.labels, zoom) if a.labels else None,
        labels_for_area=labels_for_area,
        default_blocks=cfg.default_blocks if cfg.option2 else None,
        truth=not a.no_truth,
    )
    if a.no_truth:
        full = stores["full store"].schema
        for label, c in rep.checks.items():
            if c["boxes"]:
                out = REPO_ROOT / "logs" / "presets" / f"{a.name}_{label.split()[0]}.png"
                print(
                    f"{label}: contact sheet {contact_sheet(c.pop('boxes'), full.imagery_layer, zoom, out)}"
                )
            else:
                c.pop("boxes")
    print(json.dumps({"area": rep.area, "checks": rep.checks}, indent=1))
    if not rep.ok or preset is None:
        print("REFUSED:\n  " + "\n  ".join(rep.failures), file=sys.stderr)
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    write_preset(a.out / f"{a.name}.json", preset)
    print(f"wrote {a.out / (a.name + '.json')}; add '{a.name}' to presets in configs/deploy.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
