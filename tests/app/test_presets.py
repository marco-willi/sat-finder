"""Preset classes: loaded without a store, trained at on_ready, never evicted by visitor classes."""

from __future__ import annotations

from pathlib import Path

import pytest

from satfinder.annotations.models import Annotation, SessionParams
from satfinder.annotations.sessions import new_session
from satfinder.app.presets import Preset, PresetRegistry, Showcase, write_preset
from satfinder.app.variant import Variant, variant_name

from .world import build_world


def labels(objects) -> list[Annotation]:
    boxes = {k: [b for kk, b in objects if kk == k] for k in ("easy", "water", "hard")}
    anns = [
        Annotation(box=boxes["easy"][0], label="pos"),
        Annotation(box=boxes["hard"][0], label="pos"),
    ]
    return anns + [Annotation(box=b, label="neg") for b in boxes["water"][:2]]


def make_preset(store, objects, name="pools", *, zoom=18, schema_id=None) -> Preset:
    s = new_session(name, schema_id or store.schema.schema_id, zoom, SessionParams(max_area=None))
    s.annotations = labels(objects)
    return Preset(name, s, Showcase(box=(0, 0, 512, 512), caption=f"find {name}"))


@pytest.fixture()
def world(tmp_path: Path):
    store, objects = build_world(tmp_path)
    return Variant.of(variant_name(store), store), objects


def test_empty_registry_loads(tmp_path) -> None:
    reg = PresetRegistry.load(tmp_path, [])
    assert len(reg) == 0 and reg.names() == []


def test_load_from_files_and_train(world, tmp_path) -> None:
    v, objects = world
    write_preset(tmp_path / "pools.json", make_preset(v.store, objects))
    reg = PresetRegistry.load(tmp_path, ["pools"])
    assert reg.available(v) == []  # not trained before a store is ready
    reg.on_ready(v)
    (info,) = reg.available(v)
    assert info["name"] == "pools" and info["caption"] == "find pools" and info["n_labels"] == 4


def test_zoom_mismatch_drops_one_preset_and_reanchors_another(world) -> None:
    v, objects = world
    reg = PresetRegistry([
        make_preset(v.store, objects, "z19", zoom=19),
        make_preset(v.store, objects, "old", schema_id="an-older-store"),
        make_preset(v.store, objects, "ok"),
    ])  # fmt: skip
    reg.on_ready(v)
    assert sorted(p["name"] for p in reg.available(v)) == ["ok", "old"]
    assert reg.session("old", v).schema_id == v.store.schema.schema_id


def test_discover_uses_the_trained_classifier_without_training(world, monkeypatch) -> None:
    import satfinder.app.session_service as ss

    v, objects = world
    reg = PresetRegistry([make_preset(v.store, objects)])
    reg.on_ready(v)
    monkeypatch.setattr(ss, "train_logistic", lambda *a, **k: pytest.fail("trained on request"))
    res = reg.discover("pools", v)
    assert res.candidates and res.iteration.info["retriever"] == "logistic"
    hits = [c for c in res.candidates[:6] if any(
        k in ("easy", "hard") and b[0] <= c.cx <= b[2] and b[1] <= c.cy <= b[3] for k, b in objects
    )]  # fmt: skip
    assert len(hits) >= 5  # the planted objects, not the rejected look-alike
    with pytest.raises(KeyError):
        reg.discover("nope", v)


def test_visitor_classes_do_not_evict_a_preset(world) -> None:
    v, objects = world
    reg = PresetRegistry([make_preset(v.store, objects)])
    reg.on_ready(v)
    base = labels(objects)
    for i in range(9):  # 9 distinct visitor label sets: more than the 8-entry LRU
        v.classifier(
            [*base, Annotation(box=(i * 16.0, 0, i * 16.0, 0), label="neg")], SessionParams()
        )
    assert len(v.clf_cache) == 8
    assert reg.available(v) and reg.discover("pools", v).candidates
