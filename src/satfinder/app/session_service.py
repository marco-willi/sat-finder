"""Feedback loop: seed → retrieve → propose → label → update prototypes → retrieve (ONLINE).

``discover`` is a pure function (labels in, ranked candidates out) so the web API can stay
stateless: the session lives with the user (browser), never in a shared server process.
``DiscoverySession`` is the stateful convenience wrapper for scripts, tests and notebooks.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from satfinder.annotations.models import (
    Annotation,
    Box,
    CandidateRecord,
    Iteration,
    Label,
    Session,
    SessionParams,
)
from satfinder.annotations.sessions import add_annotation, add_iteration, new_session
from satfinder.features.aggregate import vector_for
from satfinder.features.store import FeatureStore
from satfinder.proposals.base import Candidate, ProposalEngine
from satfinder.proposals.components import ConnectedComponentsEngine
from satfinder.proposals.nms import intersects, nms_ranked, select
from satfinder.retrieval.linear import LogisticRetriever, build_training_set
from satfinder.retrieval.prototypes import CosineScorer, build_query
from satfinder.retrieval.scan import BlockScorer, scan_store
from satfinder.retrieval.selection import apply_selection

LABELED_BOX_MAX_PATCHES = 160  # labelled candidate boxes can be larger than a hand-drawn seed


@dataclass
class DiscoveryResult:
    candidates: list[Candidate]  # ranked, labelled locations excluded, NMS applied
    iteration: Iteration
    n_raw: int  # components before exclusion/NMS


def engine_for(params: SessionParams) -> ProposalEngine:
    return ConnectedComponentsEngine(
        connectivity=8,
        min_area=params.min_area,
        max_area=params.max_area,
        expand=params.expand_patches,
        rank_by=params.rank_by,
    )


def tight_box(c: Candidate, patch: int = 16) -> Box:
    """The hit region of a candidate (what a label refers to), not the padded display box."""
    return (float(c.px0 * patch), float(c.py0 * patch), float(c.px1 * patch), float(c.py1 * patch))


UNCERTAIN_MARGIN = {
    "prototype": 0.15,
    "logistic": 0.3,
}  # how far below the boundary "uncertain" scans
POOL_FACTOR = 5  # non-top modes choose among the best POOL_FACTOR * k NMS-clean candidates


def resolve_retriever(params: SessionParams, annotations: Sequence[Annotation]) -> tuple[str, bool]:
    """Which retriever runs: ``(name, fell_back)``. ``auto`` uses the classifier once there are at
    least two positive and two negative annotations, else the prototype (a fallback)."""
    n_pos = sum(a.label == "pos" for a in annotations)
    n_neg = sum(a.label == "neg" for a in annotations)
    if params.retriever == "auto":
        return ("logistic", False) if n_pos >= 2 and n_neg >= 2 else ("prototype", True)
    return params.retriever, False


def train_logistic(
    store: FeatureStore, annotations: Sequence[Annotation], params: SessionParams
) -> LogisticRetriever:
    """Train the classifier on the labels (plus random background negatives). Backbone-free."""
    try:
        ts = build_training_set(
            annotations,
            store,
            n_background=params.lr_background,
            explicit_neg_share=params.lr_neg_share,
        )
    except LookupError as e:
        raise ValueError(str(e)) from e
    return LogisticRetriever(lam=params.lr_lam).fit(ts)


def discover(
    store: FeatureStore,
    annotations: Sequence[Annotation],
    params: SessionParams | None = None,
    *,
    index: int = 0,
    engine: ProposalEngine | None = None,
    retriever: str | None = None,
    scorer: LogisticRetriever | None = None,
) -> DiscoveryResult:
    """Run one retrieval round for the given labels. Needs at least one positive annotation.

    ``retriever`` overrides ``params.retriever`` (used to compare the two side by side).
    ``scorer``: an already trained classifier (a preset, or the app's per-variant cache). It is used
    as is and training is skipped, so ``info`` has no ``train_ms``; the labels still drive
    exclusion and the counts."""
    params = params or SessionParams()
    t0 = time.perf_counter()
    pos = [a for a in annotations if a.label == "pos"]
    neg = [a for a in annotations if a.label == "neg"]
    if not pos:
        raise ValueError("at least one positive annotation is required")
    n_unc = sum(a.label == "uncertain" for a in annotations)
    patch = store.schema.patch_size
    if scorer is not None:
        used, fell_back = "logistic", False
    elif retriever is None:
        used, fell_back = resolve_retriever(params, annotations)
    else:
        used, fell_back = retriever, False

    t_train = time.perf_counter()
    info: dict = {"retriever": used, "selection": params.selection, "fell_back": fell_back}
    active: BlockScorer
    if scorer is not None:
        active, boundary = scorer, params.min_prob
        info.update({k: v for k, v in scorer.info.items() if k != "train_ms"})
        info["trained"] = False  # given, not trained in this round (so no train_ms)
    elif used == "logistic":
        lr = train_logistic(store, annotations, params)
        active, boundary = lr, params.min_prob
        info.update(lr.info)
        info["train_ms"] = (time.perf_counter() - t_train) * 1000
    else:
        q = build_query(
            [vector_for(a.box, a.patches, store, LABELED_BOX_MAX_PATCHES) for a in pos],
            [vector_for(a.box, a.patches, store, LABELED_BOX_MAX_PATCHES) for a in neg],
            params.neg_weight,
        )
        active, boundary = CosineScorer(q), params.min_score
        info["train_ms"] = (time.perf_counter() - t_train) * 1000
    info["boundary"] = boundary

    # "uncertain" must look *below* the boundary: that is where the interesting patches are
    scan_at = boundary
    if params.selection == "uncertain":
        scan_at = max(boundary - UNCERTAIN_MARGIN[used], 0.05 if used == "logistic" else -1.0)
    hits, applied = scan_store(store, active, scan_at)
    eng = engine or engine_for(params)
    k = params.max_candidates
    labeled = [a.box for a in annotations]  # positives, negatives and uncertain: never re-proposed
    k_pool = k if params.selection == "top" else POOL_FACTOR * k
    zoom = store.schema.zoom
    if hasattr(eng, "ranked"):  # builds only the candidates NMS looks at (same result as below)
        n_raw, ranked = eng.ranked(hits, zoom=zoom, patch_size=patch, exclude=labeled)
        pool = nms_ranked(ranked, params.min_distance_px, params.iou_thr, k_pool)
    else:
        raw = eng.propose(hits, zoom=zoom, patch_size=patch)
        n_raw = len(raw)
        pool = select(
            raw, labeled, k=k_pool, min_distance_px=params.min_distance_px, iou_thr=params.iou_thr
        )
    cands = apply_selection(pool, params.selection, k, boundary=boundary, store=store)
    it = Iteration(
        index=index,
        params=params,
        n_pos=len(pos),
        n_neg=len(neg),
        n_uncertain=n_unc,
        threshold=applied,
        n_hits=len(hits),
        latency_ms=(time.perf_counter() - t0) * 1000,
        candidates=[
            CandidateRecord(id=c.id, box=c.box, score=c.score, max=c.max, mean=c.mean, area=c.area)
            for c in cands
        ],
        info=info,
    )
    return DiscoveryResult(cands, it, n_raw=n_raw)


# --- prototype vs classifier ---------------------------------------------------------------------
def _match(a: Candidate, b: Candidate, radius: float = 48.0) -> bool:
    ta = (a.px0 * 16.0, a.py0 * 16.0, a.px1 * 16.0, a.py1 * 16.0)
    tb = (b.px0 * 16.0, b.py0 * 16.0, b.px1 * 16.0, b.py1 * 16.0)
    return intersects(ta, tb) or math.hypot(a.cx - b.cx, a.cy - b.cy) < radius


def match_candidates(a: Sequence[Candidate], b: Sequence[Candidate]) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of two ranked candidate lists by spatial overlap → index pairs."""
    used: set[int] = set()
    pairs = []
    for i, ca in enumerate(a):
        for j, cb in enumerate(b):
            if j not in used and _match(ca, cb):
                used.add(j)
                pairs.append((i, j))
                break
    return pairs


@dataclass
class Comparison:
    prototype: DiscoveryResult
    logistic: DiscoveryResult
    pairs: list[
        tuple[int, int]
    ]  # (rank in prototype list, rank in logistic list) of matched candidates
    agreement: dict[
        int, float
    ]  # k -> share of the prototype's top-k that the classifier also has in its top-k
    rank_correlation: float | None  # Spearman over matched pairs


def compare(
    store: FeatureStore,
    annotations: Sequence[Annotation],
    params: SessionParams | None = None,
    *,
    scorer: LogisticRetriever | None = None,
) -> Comparison:
    """Run prototype and classifier on the same labels and measure how much they agree.

    ``scorer``: the classifier already trained on these labels (else it is trained here)."""
    params = params or SessionParams()
    proto = discover(store, annotations, params, retriever="prototype")
    logi = discover(store, annotations, params, retriever="logistic", scorer=scorer)
    pairs = match_candidates(proto.candidates, logi.candidates)
    agreement = {}
    for k in (10, 20, 50):
        n = min(k, len(proto.candidates))
        agreement[k] = sum(1 for i, j in pairs if i < n and j < k) / n if n else 0.0
    rho = None
    if len(pairs) >= 3:
        ri = np.argsort(np.argsort([i for i, _ in pairs]))
        rj = np.argsort(np.argsort([j for _, j in pairs]))
        rho = float(np.corrcoef(ri, rj)[0, 1])
    return Comparison(proto, logi, pairs, agreement, rho)


class DiscoverySession:
    """A session bound to a feature store: seed, run, label, run again."""

    def __init__(
        self,
        store: FeatureStore,
        session: Session | None = None,
        *,
        name: str = "untitled",
        params: SessionParams | None = None,
    ) -> None:
        self.store = store
        self.session = session or new_session(
            name, store.schema.schema_id, store.schema.zoom, params
        )
        self.last: DiscoveryResult | None = None

    def seed(self, box: Box, label: Label = "pos") -> Annotation:
        """Add a user-selected example (a click is a degenerate box)."""
        return add_annotation(self.session, Annotation(box=box, label=label, source="seed"))

    def run(self) -> DiscoveryResult:
        self.last = discover(
            self.store,
            self.session.annotations,
            self.session.params,
            index=len(self.session.iterations),
        )
        add_iteration(self.session, self.last.iteration)
        return self.last

    def label(self, candidate_ids: Sequence[str], label: Label) -> list[Annotation]:
        """Label candidates from the last run (batch review). Their hit region becomes the box."""
        if self.last is None:
            raise RuntimeError("run() first")
        by_id = {c.id: c for c in self.last.candidates}
        missing = [i for i in candidate_ids if i not in by_id]
        if missing:
            raise KeyError(f"not candidates of the last run: {missing}")
        return [
            add_annotation(
                self.session,
                Annotation(
                    box=tight_box(by_id[i], self.store.schema.patch_size),
                    label=label,
                    source="candidate",
                    candidate_id=i,
                    score=by_id[i].score,
                    patches=list(by_id[i].patches) or None,
                ),
            )
            for i in candidate_ids
        ]
