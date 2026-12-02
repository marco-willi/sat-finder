"""SQLite annotation store with versioned migrations (``PRAGMA user_version``).

Labels (``annotations``) and predictions (``iterations``) live in separate tables. Each public call
is one transaction. The store is for local/dev use; the demo Space keeps sessions in the browser.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from satfinder.annotations.models import (
    Annotation,
    CandidateRecord,
    Iteration,
    Session,
    SessionInfo,
    SessionParams,
)
from satfinder.annotations.models import now as _now

MIGRATIONS: list[str] = [
    # v1
    """
    CREATE TABLE sessions (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, schema_id TEXT NOT NULL, zoom INTEGER NOT NULL,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, params_json TEXT NOT NULL
    );
    CREATE TABLE annotations (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        x0 REAL NOT NULL, y0 REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL,
        label TEXT NOT NULL CHECK (label IN ('pos', 'neg', 'uncertain')),
        source TEXT NOT NULL, candidate_id TEXT, score REAL, created_at TEXT NOT NULL, seq INTEGER NOT NULL
    );
    CREATE INDEX annotations_session ON annotations(session_id, seq);
    CREATE TABLE iterations (
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        idx INTEGER NOT NULL, created_at TEXT NOT NULL, params_json TEXT NOT NULL,
        n_pos INTEGER NOT NULL, n_neg INTEGER NOT NULL, n_uncertain INTEGER NOT NULL,
        threshold REAL NOT NULL, n_hits INTEGER NOT NULL, latency_ms REAL,
        candidates_json TEXT NOT NULL,
        PRIMARY KEY (session_id, idx)
    );
    """,
    # v2: hit patches of labelled candidates (irregular regions; a bounding box would mix in background)
    """
    ALTER TABLE annotations ADD COLUMN patches_json TEXT
    """,
    # v3: annotation ids are unique per session, not globally (an imported copy of a session keeps
    # its annotation ids); SQLite cannot alter a primary key, so rebuild the table.
    """
    CREATE TABLE annotations_new (
        id TEXT NOT NULL,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        x0 REAL NOT NULL, y0 REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL,
        label TEXT NOT NULL CHECK (label IN ('pos', 'neg', 'uncertain')),
        source TEXT NOT NULL, candidate_id TEXT, score REAL, created_at TEXT NOT NULL, seq INTEGER NOT NULL,
        patches_json TEXT,
        PRIMARY KEY (session_id, id)
    );
    INSERT INTO annotations_new SELECT id, session_id, x0, y0, x1, y1, label, source, candidate_id, score,
        created_at, seq, patches_json FROM annotations;
    DROP TABLE annotations;
    ALTER TABLE annotations_new RENAME TO annotations;
    CREATE INDEX annotations_session ON annotations(session_id, seq)
    """,
    # v4: what the model did in an iteration (retriever used, training stats, selection mode)
    """
    ALTER TABLE iterations ADD COLUMN info_json TEXT
    """,
]


def _pj(patches: list | None) -> str | None:
    return json.dumps([list(p) for p in patches]) if patches else None


class SchemaVersionError(RuntimeError):
    """The database was written by a newer version of the code."""


class SqliteAnnotationStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    # --- versioning -------------------------------------------------------------------------
    @property
    def version(self) -> int:
        return int(self._db.execute("PRAGMA user_version").fetchone()[0])

    def _migrate(self) -> None:
        v = self.version
        if v > len(MIGRATIONS):
            raise SchemaVersionError(
                f"{self.path} has schema version {v}, this build supports up to {len(MIGRATIONS)}"
            )
        for i in range(v, len(MIGRATIONS)):
            with self._lock:
                self._db.execute("BEGIN")
                try:
                    for stmt in MIGRATIONS[i].split(";"):
                        if stmt.strip():
                            self._db.execute(stmt)
                    self._db.execute(f"PRAGMA user_version = {i + 1}")
                    self._db.execute("COMMIT")
                except Exception:
                    self._db.execute("ROLLBACK")
                    raise

    def close(self) -> None:
        self._db.close()

    # --- sessions -----------------------------------------------------------------------------
    def list_sessions(self) -> list[SessionInfo]:
        rows = self._db.execute(
            """SELECT s.id, s.name, s.updated_at,
                      (SELECT COUNT(*) FROM annotations a WHERE a.session_id = s.id) AS n_a,
                      (SELECT COUNT(*) FROM iterations i WHERE i.session_id = s.id) AS n_i
               FROM sessions s ORDER BY s.updated_at DESC, s.id"""
        ).fetchall()
        return [
            SessionInfo(id=r["id"], name=r["name"], updated_at=r["updated_at"],
                        n_annotations=r["n_a"], n_iterations=r["n_i"])
            for r in rows
        ]  # fmt: skip

    def get_session(self, session_id: str) -> Session | None:
        with self._lock:
            s = self._db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if s is None:
                return None
            anns = self._db.execute(
                "SELECT * FROM annotations WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()
            its = self._db.execute(
                "SELECT * FROM iterations WHERE session_id = ? ORDER BY idx", (session_id,)
            ).fetchall()
        return Session(
            id=s["id"], name=s["name"], schema_id=s["schema_id"], zoom=s["zoom"],
            created_at=s["created_at"], updated_at=s["updated_at"],
            params=SessionParams.model_validate_json(s["params_json"]),
            annotations=[
                Annotation(id=a["id"], box=(a["x0"], a["y0"], a["x1"], a["y1"]), label=a["label"],
                           source=a["source"], candidate_id=a["candidate_id"], score=a["score"],
                           created_at=a["created_at"], patches=json.loads(a["patches_json"]) if a["patches_json"] else None)
                for a in anns
            ],
            iterations=[
                Iteration(index=i["idx"], created_at=i["created_at"],
                          params=SessionParams.model_validate_json(i["params_json"]),
                          n_pos=i["n_pos"], n_neg=i["n_neg"], n_uncertain=i["n_uncertain"],
                          threshold=i["threshold"], n_hits=i["n_hits"], latency_ms=i["latency_ms"],
                          info=json.loads(i["info_json"]) if i["info_json"] else {},
                          candidates=[CandidateRecord.model_validate(c)
                                      for c in json.loads(i["candidates_json"])])
                for i in its
            ],
        )  # fmt: skip

    def save_session(self, session: Session) -> None:
        """Upsert the whole session (annotations and iterations are replaced) in one transaction."""
        with self._lock:
            self._db.execute("BEGIN")
            try:
                self._db.execute(
                    """INSERT INTO sessions (id, name, schema_id, zoom, created_at, updated_at, params_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(id) DO UPDATE SET name=excluded.name, schema_id=excluded.schema_id,
                           zoom=excluded.zoom, updated_at=excluded.updated_at, params_json=excluded.params_json""",
                    (session.id, session.name, session.schema_id, session.zoom, session.created_at,
                     session.updated_at, session.params.model_dump_json()),
                )  # fmt: skip
                self._db.execute("DELETE FROM annotations WHERE session_id = ?", (session.id,))
                self._db.execute("DELETE FROM iterations WHERE session_id = ?", (session.id,))
                self._db.executemany(
                    "INSERT INTO annotations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(a.id, session.id, *a.box, a.label, a.source, a.candidate_id, a.score,
                      a.created_at, n, _pj(a.patches)) for n, a in enumerate(session.annotations)],
                )  # fmt: skip
                self._db.executemany(
                    "INSERT INTO iterations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(session.id, i.index, i.created_at, i.params.model_dump_json(), i.n_pos, i.n_neg,
                      i.n_uncertain, i.threshold, i.n_hits, i.latency_ms,
                      json.dumps([c.model_dump(mode="json") for c in i.candidates]),
                      json.dumps(i.info))
                     for i in session.iterations],
                )  # fmt: skip
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    # --- incremental helpers (avoid rewriting a whole session for one click) ------------------
    def add_annotation(self, session_id: str, a: Annotation) -> None:
        with self._lock:
            seq = self._db.execute(
                "SELECT COALESCE(MAX(seq) + 1, 0) FROM annotations WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            self._db.execute(
                "INSERT INTO annotations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    a.id,
                    session_id,
                    *a.box,
                    a.label,
                    a.source,
                    a.candidate_id,
                    a.score,
                    a.created_at,
                    seq,
                    _pj(a.patches),
                ),
            )
            self._touch(session_id)

    def set_label(self, session_id: str, annotation_id: str, label: str) -> None:
        with self._lock:
            cur = self._db.execute(
                "UPDATE annotations SET label = ? WHERE id = ? AND session_id = ?",
                (label, annotation_id, session_id),
            )
            if cur.rowcount == 0:
                raise KeyError(annotation_id)
            self._touch(session_id)

    def _touch(self, session_id: str) -> None:
        self._db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (_now(), session_id))
