from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from satfinder.annotations.db import SqliteAnnotationStore
from satfinder.annotations.sessions import export_session, new_session
from satfinder.app.api import create_app

from .world import build_world


@pytest.fixture()
def env(tmp_path: Path):
    store, objects = build_world(tmp_path / "feats")
    db = SqliteAnnotationStore(tmp_path / "sessions.db")
    app = create_app(store, wmts_template="http://x/{z}/{y}/{x}.jpeg", sessions=db)
    return TestClient(app), store, objects, db


def seed_box(objects, kind="easy"):
    return next(b for k, b in objects if k == kind)


def test_info_advertises_sessions_and_defaults(env) -> None:
    client, *_ = env
    d = client.get("/api/info").json()
    assert d["sessions_enabled"] is True and d["default_params"]["min_score"] == 0.6


def test_discover_returns_ranked_candidates_and_iteration(env) -> None:
    client, _, objects, _ = env
    x0, y0, x1, y1 = seed_box(objects)
    body = {
        "annotations": [{"box": [x0, y0, x1, y1], "label": "pos", "source": "seed"}],
        "params": {"max_area": None},
    }
    r = client.post("/api/discover", json=body)
    assert r.status_code == 200
    d = r.json()
    scores = [c["score"] for c in d["candidates"]]
    assert scores == sorted(scores, reverse=True) and len(scores) > 5
    c0 = d["candidates"][0]
    assert {
        "id",
        "box",
        "px0",
        "py0",
        "px1",
        "py1",
        "lon",
        "lat",
        "area",
        "max",
        "mean",
        "score",
    } <= set(c0)
    it = d["iteration"]
    assert it["n_pos"] == 1 and it["n_neg"] == 0 and it["threshold"] == 0.6 and it["n_hits"] > 0
    assert [c["id"] for c in it["candidates"]] == [c["id"] for c in d["candidates"]]
    # the seed object itself is never proposed back
    sx = (x0 + x1) / 2
    assert all(
        not (abs(c["cx"] - sx) < 24 and abs(c["cy"] - (y0 + y1) / 2) < 24) for c in d["candidates"]
    )


def test_discover_is_stateless_same_request_same_answer(env) -> None:
    client, _, objects, _ = env
    b = list(seed_box(objects))
    body = {"annotations": [{"box": b, "label": "pos"}], "params": {"max_area": None}}
    a, c = (
        client.post("/api/discover", json=body).json(),
        client.post("/api/discover", json=body).json(),
    )
    assert [x["id"] for x in a["candidates"]] == [x["id"] for x in c["candidates"]]


def test_discover_errors(env) -> None:
    client, _, objects, _ = env
    assert client.post("/api/discover", json={"annotations": []}).status_code == 422
    neg = {"annotations": [{"box": list(seed_box(objects)), "label": "neg"}]}
    assert client.post("/api/discover", json=neg).status_code == 422
    outside = {"annotations": [{"box": [10**8, 10**8, 10**8, 10**8], "label": "pos"}]}
    r = client.post("/api/discover", json=outside)
    assert r.status_code == 422 and "extracted" in r.json()["detail"]
    assert (
        client.post(
            "/api/discover", json={"annotations": [{"box": [0, 0, 1], "label": "pos"}]}
        ).status_code
        == 422
    )


def test_heatmap_accepts_box_annotations(env) -> None:
    client, _, objects, _ = env
    b = list(seed_box(objects))
    r = client.post(
        "/api/heatmap",
        json={
            "annotations": [{"box": b, "label": "pos"}],
            "x0": 0,
            "y0": 0,
            "x1": 2048,
            "y1": 2048,
        },
    )
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.post("/api/heatmap", json={"x0": 0, "y0": 0, "x1": 9, "y1": 9}).status_code == 422


def test_sessions_crud_roundtrip(env) -> None:
    client, store, _, db = env
    assert client.get("/api/sessions").json() == []
    s = new_session("pools", store.schema.schema_id, store.schema.zoom)
    payload = export_session(s)["session"]
    assert client.put(f"/api/sessions/{s.id}", json=payload).json() == {"ok": True}
    assert [i["name"] for i in client.get("/api/sessions").json()] == ["pools"]
    assert client.get(f"/api/sessions/{s.id}").json()["id"] == s.id
    assert client.put("/api/sessions/other-id", json=payload).status_code == 422
    assert client.delete(f"/api/sessions/{s.id}").json() == {"ok": True}
    assert client.get(f"/api/sessions/{s.id}").status_code == 404
    assert db.get_session(s.id) is None


def test_sessions_are_absent_when_not_configured(tmp_path: Path) -> None:
    store, _ = build_world(tmp_path)
    client = TestClient(create_app(store, wmts_template="x"))
    assert client.get("/api/info").json()["sessions_enabled"] is False
    assert client.get("/api/sessions").status_code == 404


def test_discover_reports_retriever_and_accepts_new_params(env) -> None:
    client, _, objects, _ = env
    body = {
        "annotations": [{"box": list(seed_box(objects)), "label": "pos"}],
        "params": {
            "max_area": None,
            "retriever": "logistic",
            "selection": "diverse",
            "max_candidates": 5,
        },
    }
    d = client.post("/api/discover", json=body).json()
    info = d["iteration"]["info"]
    assert (
        info["retriever"] == "logistic" and info["selection"] == "diverse" and info["train_ms"] >= 0
    )
    assert 0 < len(d["candidates"]) <= 5 and d["iteration"]["threshold"] == 0.5
    assert (
        client.post("/api/discover", json={**body, "params": {"selection": "random"}}).status_code
        == 422
    )
    assert client.get("/api/info").json()["default_params"]["retriever"] == "auto"


def test_compare_endpoint(env) -> None:
    client, _, objects, _ = env
    body = {
        "annotations": [{"box": list(seed_box(objects)), "label": "pos"}],
        "params": {"max_area": None},
    }
    d = client.post("/api/compare", json=body).json()
    assert d["prototype"]["iteration"]["info"]["retriever"] == "prototype"
    assert d["logistic"]["iteration"]["info"]["retriever"] == "logistic"
    assert set(d["agreement"]) == {"10", "20", "50"} and all(
        0 <= v <= 1 for v in d["agreement"].values()
    )
    n_p, n_l = len(d["prototype"]["candidates"]), len(d["logistic"]["candidates"])
    assert all(i < n_p and j < n_l for i, j in d["pairs"])
    assert client.post("/api/compare", json={"annotations": []}).status_code == 422


def test_heatmap_uses_the_classifier_when_params_say_so_and_caches_training(
    env, monkeypatch
) -> None:
    import io

    import numpy as np
    from PIL import Image

    import satfinder.app.variant as api_mod  # Variant.classifier trains here

    client, store, objects, _ = env
    boxes = {k: [b for kk, b in objects if kk == k] for k in ("easy", "water", "hard")}
    anns = [
        {"box": list(boxes["easy"][0]), "label": "pos"},
        {"box": list(boxes["hard"][0]), "label": "pos"},
    ]
    anns += [{"box": list(b), "label": "neg"} for b in boxes["water"][:2]]
    x0, y0, x1, y1 = 0, 0, 128 * 16, 128 * 16
    calls = []
    real = api_mod.train_logistic
    monkeypatch.setattr(api_mod, "train_logistic", lambda *a, **k: calls.append(1) or real(*a, **k))
    body = {
        "annotations": anns,
        "params": {"retriever": "auto"},
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
    }
    r1 = client.post("/api/heatmap", json=body)
    r2 = client.post(
        "/api/heatmap", json={**body, "x0": 5, "x1": x1 - 5}
    )  # a panned view: same labels
    assert r1.status_code == r2.status_code == 200 and len(calls) == 1  # trained once, reused
    assert r1.headers["X-Score-Range"].startswith(
        "0.0000,1.0000"
    )  # probabilities, not min-max scaled cosine
    alpha = 255 - np.asarray(Image.open(io.BytesIO(r1.content)))[..., 2].astype(int)  # v1 heat

    def inside(b) -> float:
        return float(
            alpha[int(b[1] // 16) : int(b[3] // 16), int(b[0] // 16) : int(b[2] // 16)].mean()
        )

    assert (
        inside(boxes["easy"][1]) > 100 and inside(boxes["hard"][1]) > 100
    )  # unlabelled true objects light up
    assert inside(boxes["water"][3]) < 40  # the confuser the user rejected does not
    # with a single positive 'auto' falls back to the prototype (min-max scaled cosine)
    r3 = client.post("/api/heatmap", json={**body, "annotations": anns[:1]})
    assert (
        r3.status_code == 200
        and not r3.headers["X-Score-Range"].startswith("0.0000,1.0000")
        and len(calls) == 1
    )


def test_exported_session_reimports_and_reproduces_its_candidates(env) -> None:
    """B.8: a session (labels incl. candidate hit patches + params) survives JSON export/import and
    the stateless /api/discover gives identical candidates for the original and the re-imported copy."""
    import json

    from satfinder.annotations.models import Annotation
    from satfinder.annotations.sessions import add_annotation, import_session

    client, store, objects, _ = env
    s = new_session("roundtrip", store.schema.schema_id, store.schema.zoom)
    x0, y0, x1, y1 = seed_box(objects)
    add_annotation(s, Annotation(box=(x0, y0, x1, y1), label="pos", source="seed"))
    params = s.params.model_dump(mode="json") | {"max_area": None}
    first = client.post(
        "/api/discover",
        json={"annotations": [a.model_dump(mode="json") for a in s.annotations], "params": params},
    ).json()
    # label the first candidates like the gallery does (pos / neg, with their hit patches)
    for i, c in enumerate(first["candidates"][:4]):
        add_annotation(
            s,
            Annotation(
                box=tuple(c["box"]),
                label="pos" if i % 2 == 0 else "neg",
                source="candidate",
                patches=[tuple(p) for p in c.get("patches", [])] or None,
            ),
        )

    def run(sess) -> list:
        body = {
            "annotations": [a.model_dump(mode="json") for a in sess.annotations],
            "params": params,
        }
        return client.post("/api/discover", json=body).json()["candidates"]

    copy = import_session(json.loads(json.dumps(export_session(s))))  # through a real JSON file
    assert copy == s
    original = run(s)
    assert len(original) > 0 and run(copy) == original


def test_variants_are_served_side_by_side_on_the_same_labels(tmp_path: Path) -> None:
    from satfinder.features.codec_store import open_store
    from satfinder.features.compress import compress_store

    store, objects = build_world(tmp_path / "feats")
    spec = {"id": "t_l2_fp16", "variant": "other", "stages": ["l2norm", "fp16"]}
    other = open_store(compress_store(store, spec, out_root=tmp_path / "c", fit_patches=500, log=lambda m: None))  # fmt: skip
    client = TestClient(create_app({"a": store, "b": other}, wmts_template="x"))
    d = client.get("/api/info").json()
    assert [v["name"] for v in d["variants"]] == ["a", "b"]
    assert d["schema_id"] == store.schema.schema_id  # the default variant is the first
    assert d["variants"][1]["schema_id"].startswith("other_")
    body = {"annotations": [{"box": list(seed_box(objects)), "label": "pos", "source": "seed"}],
            "params": {"max_area": None}}  # fmt: skip
    for name in ("a", "b"):
        r = client.post("/api/discover", json={**body, "variant": name})
        assert r.status_code == 200 and r.json()["variant"] == name and r.json()["candidates"]
    assert client.post("/api/discover", json=body).json()["variant"] == "a"
    assert client.post("/api/discover", json={**body, "variant": "zzz"}).status_code == 404
    x0, y0, x1, y1 = seed_box(objects)
    hm = {"annotations": [{"box": [x0, y0, x1, y1], "label": "pos"}], "variant": "b",
          "x0": x0 - 200, "y0": y0 - 200, "x1": x1 + 200, "y1": y1 + 200}  # fmt: skip
    r = client.post("/api/heatmap", json=hm)
    assert r.status_code == 200 and r.headers["X-Variant"] == "b"


# --- Phase 6: gate, presets, session check, limits ------------------------------------------------
def four_labels(objects) -> list[dict]:
    boxes = {k: [b for kk, b in objects if kk == k] for k in ("easy", "water", "hard")}
    anns = [
        {"box": list(boxes["easy"][0]), "label": "pos"},
        {"box": list(boxes["hard"][0]), "label": "pos"},
    ]
    return anns + [{"box": list(b), "label": "neg"} for b in boxes["water"][:2]]


def test_info_has_phase_presets_and_overlay_cap(env) -> None:
    client, *_ = env
    d = client.get("/api/info").json()
    assert d["phase"] == "ready" and d["presets"] == [] and d["max_overlay_k"] == 6
    assert d["limits"]["labels"] == 200


def test_a_superseded_request_answers_superseded(tmp_path: Path) -> None:
    import threading
    import time

    from satfinder.app.search_gate import SearchGate

    store, objects = build_world(tmp_path)
    gate = SearchGate()
    client = TestClient(create_app(store, wmts_template="x", gate=gate))
    body = {"annotations": [{"box": list(seed_box(objects)), "label": "pos"}], "client_id": "tab"}
    hold, held = threading.Event(), threading.Event()

    def block() -> None:
        with gate.exclusive():
            held.set()
            hold.wait(10)

    out: dict[int, dict] = {}

    def post(seq: int) -> None:
        out[seq] = client.post("/api/discover", json={**body, "seq": seq}).json()

    tb = threading.Thread(target=block)
    tb.start()
    held.wait(5)
    t1 = threading.Thread(target=post, args=(1,))
    t1.start()
    while gate.latest.get("tab") != 1:
        time.sleep(0.005)
    t2 = threading.Thread(target=post, args=(2,))
    t2.start()
    while gate.latest.get("tab") != 2:
        time.sleep(0.005)
    hold.set()
    for t in (tb, t1, t2):
        t.join(10)
    assert out[1] == {"superseded": True} and out[2]["candidates"]


def test_session_check_ok_reanchored_and_409_with_and_without_sqlite(env, tmp_path) -> None:
    client, store, objects, _ = env
    bare = TestClient(create_app(build_world(tmp_path / "w2")[0], wmts_template="x"))
    for c in (client, bare):
        s = new_session("pools", store.schema.schema_id, 18)
        s.annotations = []
        body = s.model_dump(mode="json")
        assert c.post("/api/sessions/check", json=body).json()["status"] == "ok"
        old = {**body, "schema_id": "older", "iterations": []}
        d = c.post("/api/sessions/check", json=old).json()
        assert d["status"] == "reanchored" and d["session"]["schema_id"] == store.schema.schema_id
        r = c.post("/api/sessions/check", json={**body, "zoom": 19})
        assert r.status_code == 409 and "zoom 19" in r.json()["detail"]
        lst = c.post("/api/sessions/check", json=[body, {**body, "zoom": 19}]).json()["results"]
        assert [x["status"] for x in lst] == ["ok", "refused"]
        assert c.post("/api/sessions/check", json=[body] * 51).status_code == 422


def test_preset_discover_endpoint(tmp_path: Path) -> None:
    from satfinder.annotations.models import Annotation, SessionParams
    from satfinder.app.presets import Preset, PresetRegistry, Showcase

    store, objects = build_world(tmp_path)
    s = new_session("pools", store.schema.schema_id, 18, SessionParams(max_area=None))
    s.annotations = [Annotation.model_validate(a) for a in four_labels(objects)]
    reg = PresetRegistry([Preset("pools", s, Showcase(box=(0, 0, 256, 256), caption="find pools"))])
    client = TestClient(create_app(store, wmts_template="x", presets=reg))
    info = client.get("/api/info").json()
    assert [p["name"] for p in info["presets"]] == ["pools"]
    assert client.get("/api/presets").json()[0]["showcase_box"] == [0, 0, 256, 256]
    d = client.post("/api/presets/pools/discover", json={}).json()
    assert d["n_candidates"] == len(d["candidates"]) > 0 and d["ms"] >= 0
    assert d["iteration"]["info"]["retriever"] == "logistic"
    assert len(client.get("/api/presets/pools").json()["annotations"]) == 4
    assert client.post("/api/presets/nope/discover", json={}).status_code == 404


def test_limits_body_size_labels_and_box_size(env) -> None:
    client, _, objects, _ = env
    big = {"annotations": [], "pad": "x" * 1_000_100}
    assert client.post("/api/discover", json=big).status_code == 413
    many = [{"box": list(seed_box(objects)), "label": "pos"}] * 201
    assert client.post("/api/discover", json={"annotations": many}).status_code == 422
    huge = [{"box": [0, 0, 5 * 256, 100], "label": "pos"}]  # blocks are 256 px in this world
    r = client.post("/api/discover", json={"annotations": huge})
    assert r.status_code == 422 and "4 x 4 blocks" in r.json()["detail"]


def test_discover_then_heat_query_trains_once(env, monkeypatch) -> None:
    import satfinder.app.variant as vmod

    client, _, objects, _ = env
    calls = []
    real = vmod.train_logistic
    monkeypatch.setattr(vmod, "train_logistic", lambda *a, **k: calls.append(1) or real(*a, **k))
    anns = four_labels(objects) + [{"box": [0, 0, 0, 0], "label": "uncertain"}]
    params = {"max_area": None}
    d = client.post("/api/discover", json={"annotations": anns, "params": params}).json()
    assert d["iteration"]["info"]["retriever"] == "logistic" and d["iteration"]["info"]["trained"]
    q = client.post("/api/heat/query", json={"annotations": anns[:4], "params": params}).json()
    assert q["retriever"] == "logistic" and len(calls) == 1
    again = client.post("/api/discover", json={"annotations": anns, "params": params}).json()
    assert again["iteration"]["info"]["trained"] is False and len(calls) == 1


def test_preset_heat_query_scores_with_the_preset_classifier(tmp_path: Path) -> None:
    from satfinder.annotations.models import Annotation, SessionParams
    from satfinder.app.presets import Preset, PresetRegistry, Showcase

    store, objects = build_world(tmp_path)
    s = new_session("pools", store.schema.schema_id, 18, SessionParams(max_area=None))
    s.annotations = [Annotation.model_validate(a) for a in four_labels(objects)]
    reg = PresetRegistry([Preset("pools", s, Showcase(box=(0, 0, 256, 256), caption="c"))])
    client = TestClient(create_app(store, wmts_template="x", presets=reg))
    q = client.post("/api/heat/query", json={"preset": "pools"}).json()
    assert q["probability"] is True
    assert client.get(f"/api/heat/{q['id']}/0/0/0.png").status_code == 200
    assert client.post("/api/heat/query", json={"preset": "nope"}).status_code == 404


def test_search_answers_are_gzipped_and_heat_tiles_are_not(env) -> None:
    client, _, objects, _ = env
    x0, y0, x1, y1 = seed_box(objects)
    anns = [{"box": [x0, y0, x1, y1], "label": "pos", "source": "seed"}]
    gz = {"accept-encoding": "gzip"}
    r = client.post(
        "/api/discover", json={"annotations": anns, "params": {"max_area": None}}, headers=gz
    )
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip"
    assert r.json()["candidates"]  # decoded transparently
    q = client.post("/api/heat/query", json={"annotations": anns}).json()
    tile = client.get(f"/api/heat/{q['id']}/0/0/0.png", headers=gz)
    assert tile.status_code == 200 and tile.headers.get("content-encoding") is None
