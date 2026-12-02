"""make_preset: the showcase must find the planted objects inside an evaluation area."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from make_preset import check_preset, main, read_polygons

from satfinder.annotations.models import Annotation, SessionParams
from satfinder.annotations.sessions import export_session, new_session
from satfinder.imagery.geo import global_px_to_lonlat


def _world_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "app" / "world.py"
    spec = importlib.util.spec_from_file_location("satfinder_test_world", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


build_world = _world_module().build_world

WORLD_BOX = (0.0, 0.0, 128 * 16.0, 128 * 16.0)


def geojson(path: Path, boxes) -> Path:
    feats = []
    for x0, y0, x1, y1 in boxes:
        ring = [
            global_px_to_lonlat(x, y, 18)
            for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        ]
        feats.append(
            {
                "type": "Feature",
                "properties": {},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return path


@pytest.fixture()
def world(tmp_path: Path):
    store, objects = build_world(tmp_path / "feats")
    boxes = {k: [b for kk, b in objects if kk == k] for k in ("easy", "water", "hard")}
    s = new_session("pools", store.schema.schema_id, 18, SessionParams(max_area=None))
    s.annotations = [
        Annotation(box=boxes["easy"][0], label="pos"),
        Annotation(box=boxes["hard"][0], label="pos"),
    ]
    s.annotations += [Annotation(box=b, label="neg") for b in boxes["water"][:2]]
    return store, boxes, s


def run(world, tmp_path, *, truth, areas=None, session=None, box=(100.0, 100.0, 400.0, 400.0)):
    store, boxes, s = world
    polys = read_polygons(geojson(tmp_path / "truth.geojson", truth), 18)
    return check_preset(
        session or s, name="pools", caption="find pools", box=box,
        stores={"full store": store}, areas=areas or {"synthetic": WORLD_BOX}, polygons=polys,
    )  # fmt: skip


def test_a_preset_that_finds_the_planted_objects_passes(world, tmp_path) -> None:
    _, boxes, _ = world
    rep, preset = run(world, tmp_path, truth=boxes["easy"] + boxes["hard"])
    assert rep.ok and preset is not None and rep.area == "synthetic"
    assert rep.checks["full store"]["hits"] >= 8


def test_a_showcase_that_misses_is_refused(world, tmp_path) -> None:
    _, boxes, _ = world
    rep, preset = run(world, tmp_path, truth=boxes["water"])  # "truth" = the rejected look-alike
    assert not rep.ok and preset is None and "need 8 of 12" in rep.failures[0]


def test_box_outside_the_eval_areas_and_too_few_labels_are_refused(world, tmp_path) -> None:
    store, boxes, s = world
    rep, _ = run(world, tmp_path, truth=boxes["easy"], areas={"far": (1e6, 1e6, 2e6, 2e6)})
    assert any("none of the evaluation areas" in f for f in rep.failures)
    few = s.model_copy(deep=True)
    few.annotations = few.annotations[:3]
    rep, _ = run(world, tmp_path, truth=boxes["easy"], session=few)
    assert any(">= 2 Like and >= 2 Not" in f for f in rep.failures)
    other = s.model_copy(deep=True)
    other.schema_id = "older"
    rep, _ = run(world, tmp_path, truth=boxes["easy"], session=other)
    assert any("label it again on the frozen store" in f for f in rep.failures)


def test_default_blocks_must_contain_box_and_labels(world, tmp_path) -> None:
    store, boxes, s = world
    polys = read_polygons(geojson(tmp_path / "t.geojson", boxes["easy"]), 18)
    rep, _ = check_preset(
        s, name="p", caption="c", box=(10.0, 10.0, 50.0, 50.0), stores={"full store": store},
        areas={"synthetic": WORLD_BOX}, polygons=polys, default_blocks=[(0, 0)],
    )  # fmt: skip
    assert any("labels" in f and "default_blocks" in f for f in rep.failures)


def test_cli_exits_non_zero_and_writes_nothing_when_refused(world, tmp_path, monkeypatch) -> None:
    import satfinder.deploy as deploy

    store, boxes, s = world
    f = tmp_path / "s.json"
    f.write_text(json.dumps(export_session(s)))
    cfg = deploy.DeployConfig(codec="c", store=store.root.name, region="vienna_full",
                              dataset=deploy.DatasetRef(repo="u/d"))  # fmt: skip
    monkeypatch.setattr(deploy, "load_deploy", lambda *a: cfg)
    monkeypatch.setenv("SATFINDER_DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "data" / "features").mkdir(parents=True)
    (tmp_path / "data" / "features" / store.root.name).symlink_to(store.root)
    truth = geojson(tmp_path / "truth.geojson", boxes["easy"] + boxes["hard"])
    out = tmp_path / "presets"
    # the synthetic world lies far outside Vienna's evaluation areas: refused, nothing written
    argv = [str(f), "--name", "p", "--caption", "c", "--box", "100", "100", "400", "400",
            "--labels", str(truth), "--out", str(out)]  # fmt: skip
    assert main(argv) == 1 and not out.exists()


def test_no_truth_skips_area_and_accuracy_and_returns_the_cards(world, tmp_path) -> None:
    store, boxes, s = world
    rep, preset = check_preset(
        s, name="solar", caption="find solar", box=(100.0, 100.0, 400.0, 400.0),
        stores={"full store": store}, areas={"far": (1e6, 1e6, 2e6, 2e6)}, polygons=None,
        truth=False,
    )  # fmt: skip
    c = rep.checks["full store"]
    assert rep.ok and preset is not None  # the box lies in no evaluation area: not checked
    assert c["candidates"] >= 12 and len(c["boxes"]) == 12
    assert not any("evaluation areas" in f for f in rep.failures)


def test_contact_sheet_reads_local_tiles(tmp_path, monkeypatch) -> None:
    from make_preset import contact_sheet
    from PIL import Image

    monkeypatch.setenv("SATFINDER_DATA_DIR", str(tmp_path))
    tile = tmp_path / "tiles" / "lyr" / "z18" / "0" / "0.jpg"
    tile.parent.mkdir(parents=True)
    Image.new("RGB", (256, 256), "red").save(tile)
    out = contact_sheet([(10.0, 10.0, 60.0, 60.0)] * 5, "lyr", 18, tmp_path / "sheet.png", size=64)
    im = Image.open(out)
    assert im.size == (4 * 64, 2 * 64)
    assert im.getpixel((32, 40))[0] > 200  # red tile pasted
