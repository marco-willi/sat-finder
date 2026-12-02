"""Data model of a discovery session (ONLINE, pydantic).

Labels (``Annotation``) are user truth. Model output (``Iteration.candidates``) is stored separately
and never mixed into the labels. Categories are free-form: the user names the session ("pools").
Boxes are ``(x0, y0, x1, y1)`` in global pixels at the session's zoom; a degenerate box is a click.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1  # export file format version (the SQLite schema is versioned separately)
EXPORT_FORMAT = "satfinder-session"

Label = Literal["pos", "neg", "uncertain"]
Source = Literal["seed", "candidate", "manual"]
Box = tuple[float, float, float, float]


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


class Annotation(BaseModel):
    id: str = Field(default_factory=new_id)
    box: Box
    label: Label
    source: Source = "manual"
    candidate_id: str | None = None
    score: float | None = None  # model score when the user labelled it (for later analysis)
    patches: list[tuple[int, int]] | None = (
        None  # hit patches of a labelled candidate (else the box is used)
    )
    created_at: str = Field(default_factory=now)


class SessionParams(BaseModel):
    """Everything that influences a discovery run besides the labels."""

    min_score: float = 0.6  # cosine threshold for candidate patches
    neg_weight: float = 0.5  # weight of the negative prototype (v1: 0.5)
    max_candidates: int = Field(default=100, ge=1, le=1000)
    min_distance_px: float = 48.0  # NMS radius (3 patches ~ 19 m at z18)
    iou_thr: float = 0.3
    expand_patches: int = 1
    min_area: int = 1
    max_area: int | None = 2000  # drop components larger than this (threshold too low)
    rank_by: Literal["max", "mean", "sum"] = "max"
    retriever: Literal["prototype", "logistic", "auto"] = (
        "auto"  # auto: classifier once >= 2 pos and 2 neg
    )
    min_prob: float = 0.5  # probability threshold of the classifier (its decision boundary)
    selection: Literal["top", "uncertain", "diverse"] = "top"
    lr_lam: float = 1e-4  # L2 strength of the classifier (smaller = fits the labels harder)
    lr_background: int = 4000  # random patches used as implicit negatives
    lr_neg_share: float = Field(
        default=0.5, ge=0.0, le=1.0
    )  # share of the negative weight held by the user's negatives


class CandidateRecord(BaseModel):
    id: str
    box: Box
    score: float
    max: float
    mean: float
    area: int


class Iteration(BaseModel):
    """One discovery run (a prediction snapshot, not a label)."""

    index: int
    created_at: str = Field(default_factory=now)
    params: SessionParams
    n_pos: int
    n_neg: int
    n_uncertain: int
    threshold: float  # threshold actually applied (may exceed params.min_score if hits were capped)
    n_hits: int
    candidates: list[CandidateRecord]
    latency_ms: float | None = None
    info: dict[str, Any] = Field(
        default_factory=dict
    )  # retriever used, training stats, selection mode


class Session(BaseModel):
    id: str = Field(default_factory=new_id)
    name: str = "untitled"
    schema_id: str  # feature schema the boxes/candidates refer to
    zoom: int
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)
    params: SessionParams = Field(default_factory=SessionParams)
    annotations: list[Annotation] = Field(default_factory=list)
    iterations: list[Iteration] = Field(default_factory=list)

    def boxes(self, label: Label) -> list[Box]:
        return [a.box for a in self.annotations if a.label == label]

    def counts(self) -> dict[str, int]:
        return {k: len(self.boxes(k)) for k in ("pos", "neg", "uncertain")}  # type: ignore[arg-type]


class SessionInfo(BaseModel):
    id: str
    name: str
    updated_at: str
    n_annotations: int
    n_iterations: int
