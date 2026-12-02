"""Preset classes: read-only label files the server trains once per served store (ONLINE).

Design ``docs/designs/publish_demo.md`` §5. A preset is a session export (format version 1) stored as
``configs/presets/<name>.json`` with an extra ``showcase`` block (where the viewer flies to, and the
caption of the "Try it" button)::

    {"format": "satfinder-session", "version": 1, "session": {...},
     "showcase": {"box": [x0, y0, x1, y1], "caption": "find pools"}}

Labels are the source, classifiers a cache: ``on_ready(variant)`` (the loader hook; with option 2 also
called at boot on the default store) checks each preset against the variant's schema
(:func:`~satfinder.annotations.sessions.check_compatibility`), trains it on that store and keeps the
classifier in the registry's own map. Visitor classes use the variant's small LRU cache, so they never
evict a preset. A preset with another zoom is dropped (logged); the app keeps running.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from satfinder.annotations.models import Box, Session
from satfinder.annotations.sessions import (
    SessionMismatchError,
    check_compatibility,
    import_session,
)
from satfinder.app.session_service import DiscoveryResult, discover, train_logistic
from satfinder.app.variant import Variant
from satfinder.retrieval.linear import LogisticRetriever

log = logging.getLogger("satfinder.presets")


class Showcase(BaseModel):
    box: Box  # global px at the session's zoom
    caption: str


@dataclass
class Preset:
    name: str
    session: Session
    showcase: Showcase


def read_preset(path: Path, name: str | None = None) -> Preset:
    data = json.loads(Path(path).read_text())
    if "showcase" not in data:
        raise ValueError(f"{path}: a preset needs a 'showcase' block (box, caption)")
    return Preset(
        name=name or Path(path).stem,
        session=import_session(data),
        showcase=Showcase.model_validate(data["showcase"]),
    )


def write_preset(path: Path, preset: Preset) -> None:
    from satfinder.annotations.sessions import export_session

    data = export_session(preset.session)
    data["showcase"] = preset.showcase.model_dump(mode="json")
    Path(path).write_text(json.dumps(data, indent=1) + "\n")


@dataclass
class _Trained:
    session: Session  # re-anchored to the variant's schema id if needed
    retriever: LogisticRetriever


class PresetRegistry:
    def __init__(self, presets: list[Preset] | None = None) -> None:
        self._presets = {p.name: p for p in presets or []}
        self._trained: dict[tuple[str, str], _Trained] = {}  # (variant name, preset name)
        self._done: set[str] = set()  # variant names on_ready ran for
        self._lock = threading.Lock()

    @classmethod
    def load(cls, directory: Path, names: list[str]) -> PresetRegistry:
        """Read ``<directory>/<name>.json`` for each name (no store needed)."""
        return cls([read_preset(Path(directory) / f"{n}.json", n) for n in names])

    def __len__(self) -> int:
        return len(self._presets)

    def names(self) -> list[str]:
        return list(self._presets)

    def on_ready(self, variant: Variant) -> None:
        """Check and train every preset on ``variant`` (replaces what was trained for that name)."""
        schema = variant.store.schema
        trained: dict[str, _Trained] = {}
        for p in self._presets.values():
            try:
                s, status = check_compatibility(p.session, schema)
            except SessionMismatchError as e:
                log.warning("preset %s dropped: %s", p.name, e)
                continue
            if status == "reanchored":
                log.info("preset %s re-anchored to %s", p.name, schema.schema_id)
            try:
                lr = train_logistic(variant.store, s.annotations, s.params)
            except ValueError as e:  # labels outside this store's blocks
                log.warning("preset %s dropped: %s", p.name, e)
                continue
            trained[p.name] = _Trained(s, lr)
        with self._lock:
            for k in [k for k in self._trained if k[0] == variant.name]:
                del self._trained[k]
            self._trained.update({(variant.name, n): t for n, t in trained.items()})
            self._done.add(variant.name)

    def ensure(self, variant: Variant) -> None:
        """Train for ``variant`` unless done already (fixed local holders: no loader hook runs)."""
        if self._presets and variant.name not in self._done:
            self.on_ready(variant)

    def available(self, variant: Variant) -> list[dict]:
        """The presets trained on ``variant``: name, caption and showcase box (for ``/api/info``)."""
        with self._lock:
            return [
                {
                    "name": n,
                    "caption": self._presets[n].showcase.caption,
                    "showcase_box": list(self._presets[n].showcase.box),
                    "n_labels": len(t.session.annotations),
                }
                for (vn, n), t in self._trained.items()
                if vn == variant.name
            ]

    def session(self, name: str, variant: Variant) -> Session:
        """The preset's labels as used on ``variant`` ("Use as starting point" copies them)."""
        with self._lock:
            t = self._trained.get((variant.name, name))
        if t is None:
            raise KeyError(name)
        return t.session.model_copy(deep=True)

    def retriever(self, name: str, variant: Variant) -> LogisticRetriever:
        """The preset's classifier trained on ``variant`` (the showcase overlay scores with it)."""
        with self._lock:
            t = self._trained.get((variant.name, name))
        if t is None:
            raise KeyError(name)
        return t.retriever

    def discover(self, name: str, variant: Variant, *, index: int = 0) -> DiscoveryResult:
        """One discovery round with the preset's classifier trained at ``on_ready`` (no training)."""
        with self._lock:
            t = self._trained.get((variant.name, name))
        if t is None:
            raise KeyError(name)
        return discover(
            variant.store, t.session.annotations, t.session.params, index=index, scorer=t.retriever
        )
