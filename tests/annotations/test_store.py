import sqlite3
from pathlib import Path

import pytest

from satfinder.annotations.db import MIGRATIONS, SchemaVersionError, SqliteAnnotationStore
from satfinder.annotations.models import (
    Annotation,
    CandidateRecord,
    Iteration,
    SessionParams,
)
from satfinder.annotations.sessions import (
    MemoryAnnotationStore,
    add_annotation,
    add_iteration,
    export_session,
    import_session,
    new_session,
    remove_annotations,
    set_labels,
)


def make_session():
    s = new_session("pools", "schema-x", 18, SessionParams(min_score=0.7, max_area=None))
    add_annotation(s, Annotation(box=(10, 20, 30, 40), label="pos", source="seed"))
    add_annotation(s, Annotation(box=(50, 60, 50, 60), label="neg", candidate_id="c1", score=0.8))
    add_annotation(
        s,
        Annotation(
            box=(1, 2, 3, 4), label="uncertain", source="candidate", patches=[(1, 2), (3, 4)]
        ),
    )
    add_iteration(
        s,
        Iteration(
            index=0, params=s.params, n_pos=1, n_neg=1, n_uncertain=1, threshold=0.7, n_hits=12,
            latency_ms=12.5,
            info={"retriever": "logistic", "train_ms": 3.5},
            candidates=[CandidateRecord(id="c1", box=(0, 0, 9, 9), score=0.9, max=0.9, mean=0.8, area=3)],
        ),
    )  # fmt: skip
    return s


@pytest.fixture(params=["sqlite", "memory"])
def store(request: pytest.FixtureRequest, tmp_path: Path):
    return (
        SqliteAnnotationStore(tmp_path / "s.db")
        if request.param == "sqlite"
        else MemoryAnnotationStore()
    )


def test_roundtrip_preserves_everything(store) -> None:
    s = make_session()
    store.save_session(s)
    got = store.get_session(s.id)
    assert got == s
    assert got.counts() == {"pos": 1, "neg": 1, "uncertain": 1}
    assert [i.n_hits for i in got.iterations] == [12]
    assert store.get_session("nope") is None


def test_list_save_update_delete(store) -> None:
    a, b = make_session(), make_session()
    b.name = "water"
    store.save_session(a)
    store.save_session(b)
    infos = {i.id: i for i in store.list_sessions()}
    assert (
        set(infos) == {a.id, b.id}
        and infos[b.id].name == "water"
        and infos[a.id].n_annotations == 3
    )
    a.annotations.pop()
    store.save_session(a)  # upsert replaces annotations
    assert len(store.get_session(a.id).annotations) == 2
    store.delete_session(a.id)
    assert store.get_session(a.id) is None and [i.id for i in store.list_sessions()] == [b.id]


def test_labels_survive_restart(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    db = SqliteAnnotationStore(path)
    s = make_session()
    db.save_session(s)
    db.add_annotation(s.id, Annotation(box=(7, 7, 9, 9), label="pos", source="candidate"))
    db.set_label(s.id, s.annotations[2].id, "pos")
    db.close()
    again = SqliteAnnotationStore(path).get_session(s.id)  # "restart": a fresh connection
    assert [a.label for a in again.annotations] == ["pos", "neg", "pos", "pos"]
    assert again.annotations[3].box == (7, 7, 9, 9)  # insertion order kept
    with pytest.raises(KeyError):
        SqliteAnnotationStore(path).set_label(s.id, "missing", "pos")


def test_predictions_are_separate_from_labels(tmp_path: Path) -> None:
    db = SqliteAnnotationStore(tmp_path / "s.db")
    db.save_session(make_session())
    tables = {r[0] for r in db._db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"annotations", "iterations"} <= tables
    cols = {r[1] for r in db._db.execute("PRAGMA table_info(annotations)")}
    assert "candidates_json" not in cols and "threshold" not in cols  # no model output in labels


def test_schema_version_is_recorded_and_checked(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    db = SqliteAnnotationStore(path)
    assert db.version == len(MIGRATIONS) == 4
    db.close()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA user_version = 99")  # a database from a future version
    conn.commit()
    conn.close()
    with pytest.raises(SchemaVersionError, match="99"):
        SqliteAnnotationStore(path)
    # reopening an up-to-date db is a no-op
    fresh = tmp_path / "f.db"
    SqliteAnnotationStore(fresh).close()
    assert SqliteAnnotationStore(fresh).version == 4


def test_delete_cascades(tmp_path: Path) -> None:
    db = SqliteAnnotationStore(tmp_path / "s.db")
    s = make_session()
    db.save_session(s)
    db.delete_session(s.id)
    for t in ("annotations", "iterations"):
        assert db._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0


def test_label_validation_in_db(tmp_path: Path) -> None:
    db = SqliteAnnotationStore(tmp_path / "s.db")
    s = make_session()
    db.save_session(s)
    with pytest.raises(sqlite3.IntegrityError):
        db._db.execute(
            "UPDATE annotations SET label = 'maybe' WHERE id = ?", (s.annotations[0].id,)
        )


def test_batch_label_and_remove() -> None:
    s = make_session()
    ids = [a.id for a in s.annotations]
    assert set_labels(s, ids[:2], "uncertain") == 2
    assert [a.label for a in s.annotations] == ["uncertain", "uncertain", "uncertain"]
    with pytest.raises(KeyError):
        set_labels(s, ["nope"], "pos")
    assert remove_annotations(s, ids[:1]) == 1 and len(s.annotations) == 2


def test_export_import_roundtrip_and_version_check() -> None:
    s = make_session()
    data = export_session(s)
    assert data["format"] == "satfinder-session" and data["version"] == 1
    assert import_session(data) == s
    with pytest.raises(ValueError, match="not a satfinder-session"):
        import_session({"format": "other"})
    with pytest.raises(ValueError, match="unsupported session version"):
        import_session({**data, "version": 2})


def test_v1_database_is_upgraded_in_place(tmp_path: Path) -> None:
    """A database written by the first release (schema v1, no patches column) opens and upgrades."""
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(MIGRATIONS[0])
    conn.execute("PRAGMA user_version = 1")
    conn.execute(
        "INSERT INTO sessions VALUES ('s1', 'old', 'sch', 18, 't', 't', ?)",
        (SessionParams().model_dump_json(),),
    )
    conn.execute(
        "INSERT INTO annotations VALUES ('a1', 's1', 1, 2, 3, 4, 'pos', 'seed', NULL, NULL, 't', 0)"
    )
    conn.commit()
    conn.close()
    db = SqliteAnnotationStore(path)
    assert db.version == 4
    s = db.get_session("s1")
    assert (
        s.name == "old"
        and s.annotations[0].box == (1, 2, 3, 4)
        and s.annotations[0].patches is None
    )
    db.add_annotation("s1", Annotation(box=(5, 6, 7, 8), label="neg", patches=[(9, 9)]))
    assert db.get_session("s1").annotations[1].patches == [(9, 9)]


def test_patches_roundtrip_in_both_stores(store) -> None:
    s = make_session()
    store.save_session(s)
    got = store.get_session(s.id)
    assert got.annotations[2].patches == [(1, 2), (3, 4)] and got.annotations[0].patches is None


def test_imported_copy_of_a_session_may_reuse_annotation_ids(tmp_path: Path) -> None:
    db = SqliteAnnotationStore(tmp_path / "s.db")
    a = make_session()
    b = import_session(export_session(a)).model_copy(update={"id": "copy0000001", "name": "copy"})
    db.save_session(a)
    db.save_session(b)  # same annotation ids, different session id
    assert [x.id for x in db.get_session("copy0000001").annotations] == [
        x.id for x in a.annotations
    ]
    db.delete_session(a.id)
    assert len(db.get_session("copy0000001").annotations) == 3  # the copy is unaffected


def test_iteration_info_roundtrips(store) -> None:
    s = make_session()
    store.save_session(s)
    assert store.get_session(s.id).iterations[0].info == {"retriever": "logistic", "train_ms": 3.5}


# --- session rule (Phase 6, design publish_demo.md §6) ---------------------------------------------
def test_check_compatibility_zoom_schema_and_same() -> None:
    from satfinder.annotations.sessions import SessionMismatchError, check_compatibility
    from satfinder.features.schema import FeatureSchema

    schema = FeatureSchema(dim=8, block_tiles=1)
    s = make_session()
    s.schema_id = schema.schema_id
    same, status = check_compatibility(s, schema)
    assert status == "ok" and same is s

    s.schema_id = "older-store"
    re, status = check_compatibility(s, schema)
    assert status == "reanchored" and re.schema_id == schema.schema_id and re.iterations == []
    assert re.annotations == s.annotations  # labels kept
    assert s.schema_id == "older-store" and len(s.iterations) == 1  # input untouched

    other_zoom = FeatureSchema(dim=8, block_tiles=1, zoom=19)
    with pytest.raises(SessionMismatchError, match="zoom 18.*zoom 19"):
        check_compatibility(s, other_zoom)
