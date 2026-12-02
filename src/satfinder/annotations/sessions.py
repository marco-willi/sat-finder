"""Pure operations on sessions, the store protocol, an in-memory store and JSON export/import."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal, Protocol

from satfinder.annotations.models import (
    EXPORT_FORMAT,
    SCHEMA_VERSION,
    Annotation,
    Iteration,
    Label,
    Session,
    SessionInfo,
    SessionParams,
    now,
)

if TYPE_CHECKING:
    from satfinder.features.schema import FeatureSchema


class AnnotationStore(Protocol):
    """Persistence of whole sessions (SQLite for local use; in-memory/browser for the Space)."""

    def list_sessions(self) -> list[SessionInfo]: ...
    def get_session(self, session_id: str) -> Session | None: ...
    def save_session(self, session: Session) -> None: ...
    def delete_session(self, session_id: str) -> None: ...


class MemoryAnnotationStore:
    """Dict-backed store (tests, ephemeral use). Stores deep copies so callers cannot alias state."""

    def __init__(self) -> None:
        self._s: dict[str, Session] = {}

    def list_sessions(self) -> list[SessionInfo]:
        return sorted(
            (session_info(s) for s in self._s.values()), key=lambda i: i.updated_at, reverse=True
        )

    def get_session(self, session_id: str) -> Session | None:
        s = self._s.get(session_id)
        return s.model_copy(deep=True) if s else None

    def save_session(self, session: Session) -> None:
        self._s[session.id] = session.model_copy(deep=True)

    def delete_session(self, session_id: str) -> None:
        self._s.pop(session_id, None)


def session_info(s: Session) -> SessionInfo:
    return SessionInfo(
        id=s.id,
        name=s.name,
        updated_at=s.updated_at,
        n_annotations=len(s.annotations),
        n_iterations=len(s.iterations),
    )


def new_session(
    name: str, schema_id: str, zoom: int, params: SessionParams | None = None
) -> Session:
    return Session(name=name, schema_id=schema_id, zoom=zoom, params=params or SessionParams())


def add_annotation(session: Session, annotation: Annotation) -> Annotation:
    session.annotations.append(annotation)
    session.updated_at = now()
    return annotation


def set_labels(session: Session, ids: Iterable[str], label: Label) -> int:
    """Relabel annotations (batch review); unknown ids are an error. Returns the number changed."""
    wanted = set(ids)
    found = {a.id for a in session.annotations}
    if wanted - found:
        raise KeyError(f"unknown annotation ids: {sorted(wanted - found)}")
    for a in session.annotations:
        if a.id in wanted:
            a.label = label
    session.updated_at = now()
    return len(wanted)


def remove_annotations(session: Session, ids: Iterable[str]) -> int:
    drop = set(ids)
    before = len(session.annotations)
    session.annotations = [a for a in session.annotations if a.id not in drop]
    session.updated_at = now()
    return before - len(session.annotations)


def add_iteration(session: Session, iteration: Iteration) -> Iteration:
    session.iterations.append(iteration)
    session.updated_at = now()
    return iteration


# --- JSON export / import (browser download/upload, version-checked) -----------------------------
def export_session(session: Session) -> dict:
    return {
        "format": EXPORT_FORMAT,
        "version": SCHEMA_VERSION,
        "session": session.model_dump(mode="json"),
    }


class SessionMismatchError(ValueError):
    """A session cannot be used on the served store (different zoom: the boxes mean other places)."""


Status = Literal["ok", "reanchored"]


def check_compatibility(session: Session, schema: FeatureSchema) -> tuple[Session, Status]:
    """Can ``session`` be used on a store with ``schema``? (design ``publish_demo.md`` §6)

    * different zoom → :class:`SessionMismatchError` (boxes are global px at the session's zoom);
    * same zoom, different ``schema_id`` → ``reanchored``: labels kept, stored iterations cleared
      (they were predictions of another feature set), ``schema_id`` set to the served store;
    * same ``schema_id`` → ``ok``, the session unchanged.

    All planned stores share zoom, patch size and block size, so labels stay valid across rebuilds.
    The input is never modified; a re-anchored session is a copy.
    """
    if session.zoom != schema.zoom:
        raise SessionMismatchError(
            f"session “{session.name}” was made at zoom {session.zoom}, the served features are at "
            f"zoom {schema.zoom}; its labels cannot be used here"
        )
    if session.schema_id == schema.schema_id:
        return session, "ok"
    s = session.model_copy(deep=True)
    s.iterations = []
    s.schema_id = schema.schema_id
    return s, "reanchored"


def import_session(data: dict) -> Session:
    if data.get("format") != EXPORT_FORMAT:
        raise ValueError(f"not a {EXPORT_FORMAT} file (format={data.get('format')!r})")
    v = data.get("version")
    if not isinstance(v, int) or v > SCHEMA_VERSION:
        raise ValueError(
            f"unsupported session version {v!r} (this build reads <= {SCHEMA_VERSION})"
        )
    return Session.model_validate(data["session"])
