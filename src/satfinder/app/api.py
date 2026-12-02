"""v2 FastAPI backend (ONLINE): viewport heatmaps and top-k search over a FeatureStore.

Coordinates are *global pixels at the store's zoom* (the same space OpenSeadragon uses when the
basemap is the WMTS pyramid), so no per-region image coordinates exist any more.

Several feature stores of the same geometry ("variants", e.g. with and without positional debiasing)
can be served side by side; every request names one with ``variant`` (default: the first). Labels are
global pixel boxes, so the same labels work on every variant.

City-wide work (discover, compare, top-k, the legacy heatmap, preset discovery and the classifier
training of a heat query) runs through the :class:`~satfinder.app.search_gate.SearchGate`: one job at a
time, a queued job of a tab that has sent a newer ``seq`` answers ``{"superseded": true}``. Overlay
tiles bypass it (design ``docs/designs/publish_demo.md`` §4).
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from satfinder.annotations.models import Annotation, Box, Session, SessionParams
from satfinder.annotations.sessions import (
    AnnotationStore,
    SessionMismatchError,
    check_compatibility,
)
from satfinder.app.colormap import render
from satfinder.app.heat_tiles import MAX_K, HeatTiles
from satfinder.app.presets import PresetRegistry
from satfinder.app.runtime import StoreHolder
from satfinder.app.search_gate import SearchGate, Superseded
from satfinder.app.session_service import compare, discover, resolve_retriever
from satfinder.app.variant import GEOMETRY, Variant, variant_name  # noqa: F401 - re-exported
from satfinder.config import REPO_ROOT
from satfinder.features.aggregate import vector_for
from satfinder.features.store import FeatureStore
from satfinder.imagery.geo import global_px_to_lonlat
from satfinder.retrieval.prototypes import CosineScorer, PrototypeRetriever, build_query

MAX_VIEW_PATCHES = 640  # per side (~4 km at z18); larger views are refused ("zoom in")
MAX_BODY_BYTES = 1_000_000  # request bodies above this answer 413
MAX_LABELS = 200  # labels per request or session (422 above)
MAX_BOX_BLOCKS = 4  # a label box may span at most 4 x 4 blocks (422 above)
MAX_IMPORT_SESSIONS = 50  # sessions per /api/sessions/check list (422 above)


class Gated(BaseModel):
    """Fields of every request that goes through the search gate (``client_id`` per browser tab)."""

    client_id: str | None = Field(default=None, max_length=64)
    seq: int = 0


class Point(BaseModel):
    gx: float = Field(description="global pixel x at the store zoom")
    gy: float
    label: Literal["pos", "neg"] = "pos"


class BoxAnn(BaseModel):
    """A labelled example: a box in global px (``x1 <= x0`` or ``y1 <= y0`` means a click)."""

    box: tuple[float, float, float, float]
    label: Literal["pos", "neg"] = "pos"
    patches: list[tuple[int, int]] | None = None


class HeatQueryRequest(Gated):
    """Labels + settings of a heatmap; registered once, then tiles are fetched by its id."""

    points: list[Point] = []
    annotations: list[BoxAnn] = []
    params: SessionParams | None = None  # when given, the same retriever as discover
    neg_weight: float = 0.5
    variant: str | None = None
    preset: str | None = None  # the showcase: score with the preset's classifier (labels ignored)


class HeatmapRequest(Gated):
    points: list[Point] = []
    annotations: list[BoxAnn] = []
    x0: float
    y0: float
    x1: float
    y1: float
    neg_weight: float = 0.5
    params: SessionParams | None = (
        None  # when given, the heatmap uses the same retriever as discover
    )
    variant: str | None = None


class DiscoverRequest(Gated):
    annotations: list[Annotation]
    params: SessionParams = SessionParams()
    index: int = 0
    variant: str | None = None


class TopKRequest(Gated):
    points: list[Point] = []
    annotations: list[BoxAnn] = []
    k: int = Field(default=50, ge=1, le=2000)
    neg_weight: float = 0.5
    variant: str | None = None


class PresetDiscoverRequest(Gated):
    variant: str | None = None


SUPERSEDED_BODY = {"superseded": True}


def _png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", compress_level=1)
    return buf.getvalue()


class _TooLarge(Exception):
    pass


class BodyLimit:
    """ASGI middleware: request bodies above ``limit`` bytes answer 413 (by header, or by counting)."""

    def __init__(self, app, limit: int = MAX_BODY_BYTES) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        too_large = JSONResponse(
            status_code=413, content={"detail": f"request body above {self.limit} bytes"}
        )
        cl = dict(scope.get("headers") or []).get(b"content-length")
        if cl is not None and cl.isdigit() and int(cl) > self.limit:
            await too_large(scope, receive, send)
            return
        seen, started = 0, False

        async def counted():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.limit:
                    raise _TooLarge
            return msg

        async def tracked(msg) -> None:
            nonlocal started
            started = started or msg["type"] == "http.response.start"
            await send(msg)

        try:
            await self.app(scope, counted, tracked)
        except _TooLarge:
            if not started:
                await too_large(scope, receive, send)


class NotReady(Exception):
    """No store is served yet (phase ``starting``): search endpoints answer 503."""

    def __init__(self, phase: str) -> None:
        super().__init__(phase)
        self.phase = phase


def create_app(
    store: StoreHolder | FeatureStore | dict[str, FeatureStore],
    *,
    wmts_template: str,
    attribution: str = "",
    static_dir: Path | None = None,
    sessions: AnnotationStore | None = None,
    max_overlay_k: int = MAX_K,
    gate: SearchGate | None = None,
    presets: PresetRegistry | None = None,
) -> FastAPI:
    """``store``: a ``StoreHolder`` (the Space), or one feature store, or several ``{name: store}`` of
    the same geometry (variants), which are wrapped in a fixed holder.

    ``gate``: the search gate (default: a new one; the holder's swap then waits for it).
    ``presets``: preset classes (default: none). Variants served already are trained at once; the
    loader trains the store it swaps in (``on_ready`` hook, set up by ``app.py``)."""
    app = FastAPI(title="satfinder v2")
    app.add_middleware(BodyLimit)
    # a search answer is ~170 kB of JSON (candidates with their hit patches); images stay as they are
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)
    holder = store if isinstance(store, StoreHolder) else StoreHolder.fixed(store)
    gate = gate or SearchGate()
    presets = presets or PresetRegistry()
    holder.exclusive = gate.exclusive
    for v0 in holder.variants().values():
        presets.ensure(v0)
    app.state.gate, app.state.presets, app.state.holder = gate, presets, holder

    @app.exception_handler(NotReady)
    def not_ready(_request, exc: NotReady) -> JSONResponse:
        return JSONResponse(status_code=503, content={"phase": exc.phase})

    def get(name: str | None) -> Variant:
        """The variant a request works on, read once at its start."""
        try:
            v = holder.current(name)
        except KeyError:
            have = ", ".join(holder.variants())
            raise HTTPException(404, f"unknown variant {name!r} (have: {have})") from None
        if v is None:
            raise NotReady(str(holder.phase))
        return v

    def check_labels(v: Variant, boxes: list[Box]) -> None:
        """Bounded work per request: at most ``MAX_LABELS`` labels, boxes of at most 4 x 4 blocks."""
        if len(boxes) > MAX_LABELS:
            raise HTTPException(422, f"too many labels ({len(boxes)} > {MAX_LABELS})")
        side = MAX_BOX_BLOCKS * v.store.n * v.store.schema.patch_size
        for b in boxes:
            if b[2] - b[0] > side or b[3] - b[1] > side:
                raise HTTPException(
                    422, f"label box larger than {MAX_BOX_BLOCKS} x {MAX_BOX_BLOCKS} blocks"
                )

    def gated_answer(res):
        return SUPERSEDED_BODY if isinstance(res, Superseded) else res

    def examples_of(points: list[Point], anns: list[BoxAnn], label: str) -> list[BoxAnn]:
        clicks = [
            BoxAnn(box=(q.gx, q.gy, q.gx, q.gy), label=q.label) for q in points if q.label == label
        ]
        return clicks + [a for a in anns if a.label == label]

    def make_query(
        v: Variant, r: PrototypeRetriever, points: list[Point], anns: list[BoxAnn]
    ) -> np.ndarray:
        pos, neg = examples_of(points, anns, "pos"), examples_of(points, anns, "neg")
        if not pos:
            raise HTTPException(422, "at least one positive example is required")
        try:
            return build_query(
                [vector_for(a.box, a.patches, v.store, 160) for a in pos],
                [vector_for(a.box, a.patches, v.store, 160) for a in neg],
                r.neg_weight,
            )
        except LookupError as e:
            raise HTTPException(422, f"{e} (select inside the extracted area)") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/api/health")
    def health() -> dict:
        v = holder.current()
        return {
            "status": "ok",
            "phase": str(holder.phase),
            "schema_id": v.store.schema.schema_id if v else None,
            "n_blocks": len(v.store) if v else 0,
            "timings": holder.timings.as_dict(),
            "download_progress": list(holder.progress) if holder.progress else None,
        }

    @app.get("/api/info")
    def info() -> dict:
        static = {
            "phase": str(holder.phase),
            "wmts_template": wmts_template,
            "attribution": attribution,
            "max_view_patches": MAX_VIEW_PATCHES,
            "max_overlay_k": max_overlay_k,
            "sessions_enabled": sessions is not None,
            "default_params": SessionParams().model_dump(),
        }
        first = holder.current()
        if first is None:  # starting: only what needs no store
            return {**static, "presets": []}
        return {
            **first.info(),  # the default variant (backwards compatible)
            "zoom": first.store.schema.zoom,
            "patch_size": first.store.schema.patch_size,
            "variants": [v.info() for v in holder.variants().values()],
            "presets": presets.available(first),
            "limits": {
                "labels": MAX_LABELS,
                "box_blocks": MAX_BOX_BLOCKS,
                "body_bytes": MAX_BODY_BYTES,
                "import_sessions": MAX_IMPORT_SESSIONS,
            },
            **static,
        }

    @app.post("/api/heatmap")
    async def heatmap(req: HeatmapRequest):
        """Legacy one-PNG heatmap of a view (the viewer uses tiles); gated like a search."""
        return gated_answer(await gate.run(req.client_id, req.seq, lambda: heatmap_job(req)))

    def heatmap_job(req: HeatmapRequest) -> Response:
        t0 = time.perf_counter()
        v = get(req.variant)
        check_labels(
            v, [a.box for a in req.annotations] + [(q.gx, q.gy, q.gx, q.gy) for q in req.points]
        )
        ext, p = v.ext, v.store.schema.patch_size
        use_lr, lr = False, None
        if req.params is not None:
            anns = [
                Annotation(box=a.box, label=a.label, patches=a.patches)
                for a in req.annotations
                if a.label in ("pos", "neg")
            ] + [Annotation(box=(q.gx, q.gy, q.gx, q.gy), label=q.label) for q in req.points]
            if not any(a.label == "pos" for a in anns):
                raise HTTPException(422, "at least one positive example is required")
            if resolve_retriever(req.params, anns)[0] == "logistic":
                try:
                    lr = v.classifier(anns, req.params)
                except ValueError as e:
                    raise HTTPException(422, f"{e} (select inside the extracted area)") from e
                use_lr = True
            r = PrototypeRetriever(v.store, neg_weight=req.params.neg_weight)
        else:
            r = PrototypeRetriever(v.store, neg_weight=req.neg_weight)
        q = None if use_lr else make_query(v, r, req.points, req.annotations)
        px0, py0 = max(int(req.x0 // p), ext[0]), max(int(req.y0 // p), ext[1])
        px1, py1 = min(int(-(-req.x1 // p)), ext[2]), min(int(-(-req.y1 // p)), ext[3])
        if px1 <= px0 or py1 <= py0:
            return Response(
                _png(np.zeros((1, 1, 4), np.uint8)),
                media_type="image/png",
                headers={"X-Heat-Rect": "0,0,1,1"},
            )
        if px1 - px0 > MAX_VIEW_PATCHES or py1 - py0 > MAX_VIEW_PATCHES:
            raise HTTPException(
                413,
                f"view too large ({px1 - px0}x{py1 - py0} patches > {MAX_VIEW_PATCHES}); zoom in",
            )
        if use_lr:
            s, ok = lr.score_window(v.store, px0, py0, px1, py1)
        else:
            s, ok = r.score_window(q, px0, py0, px1, py1)
        rgba, lo, hi = render(s, ok, probability=use_lr)  # v1 colours (app/colormap.py)
        headers = {
            "X-Heat-Rect": f"{px0 * p},{py0 * p},{(px1 - px0) * p},{(py1 - py0) * p}",
            "X-Score-Range": f"{lo:.4f},{hi:.4f}",
            "X-Latency-Ms": f"{(time.perf_counter() - t0) * 1000:.0f}",
            "X-Variant": v.name,
        }
        return Response(_png(rgba), media_type="image/png", headers=headers)

    tiles = HeatTiles(max_k=max_overlay_k)
    blank = _png(np.zeros((1, 1, 4), np.uint8))

    @app.post("/api/heat/query")
    async def heat_query(req: HeatQueryRequest) -> dict:
        """Register a heatmap; the viewer then fetches ``/api/heat/{id}/{k}/{tx}/{ty}.png`` tiles.

        A query that needs the trained finder goes through the gate (training scans the store);
        the quick-match query is a few vector sums and answers at once. A ``preset`` query scores
        with the preset's classifier trained at startup (no training, not gated)."""
        if req.preset is not None:
            return preset_heat_query(req.preset, req.variant)
        labels = [Annotation(box=(0, 0, 0, 0), label=a.label) for a in req.annotations] + [
            Annotation(box=(0, 0, 0, 0), label=q.label) for q in req.points
        ]
        logistic = req.params is not None and resolve_retriever(req.params, labels)[0] == "logistic"
        if not logistic:
            return heat_query_job(req)
        return gated_answer(await gate.run(req.client_id, req.seq, lambda: heat_query_job(req)))

    def heat_query_job(req: HeatQueryRequest) -> dict:
        v = get(req.variant)
        check_labels(
            v, [a.box for a in req.annotations] + [(q.gx, q.gy, q.gx, q.gy) for q in req.points]
        )
        anns = [a for a in req.annotations if a.label in ("pos", "neg")]
        labels = [[list(a.box), a.label, a.patches] for a in anns] + [
            [[q.gx, q.gy, q.gx, q.gy], q.label, None] for q in req.points
        ]
        params = req.params
        logistic = False
        if params is not None:
            full = [Annotation(box=a.box, label=a.label, patches=a.patches) for a in anns] + [
                Annotation(box=(q.gx, q.gy, q.gx, q.gy), label=q.label) for q in req.points
            ]
            if not any(a.label == "pos" for a in full):
                raise HTTPException(422, "at least one positive example is required")
            logistic = resolve_retriever(params, full)[0] == "logistic"
        if logistic:
            assert params is not None
            try:
                scorer = v.classifier(full, params)
            except ValueError as e:
                raise HTTPException(422, f"{e} (select inside the extracted area)") from e
            identity = [
                "logistic",
                labels,
                params.lr_lam,
                params.lr_background,
                params.lr_neg_share,
            ]
        else:
            nw = params.neg_weight if params is not None else req.neg_weight
            r = PrototypeRetriever(v.store, neg_weight=nw)
            scorer = CosineScorer(make_query(v, r, req.points, req.annotations))
            identity = ["prototype", labels, nw]
        q = tiles.register(v.store, scorer, logistic, identity)
        return {
            "id": q.id,
            "variant": v.name,
            "retriever": "logistic" if logistic else "prototype",
            "probability": q.probability,
            "score_range": [q.lo, q.hi],
            "tile_patches": v.store.n,
            "max_k": max_overlay_k,
        }

    def preset_heat_query(name: str, variant: str | None) -> dict:
        v = get(variant)
        try:
            scorer = presets.retriever(name, v)
        except KeyError:
            raise HTTPException(404, f"unknown preset {name!r}") from None
        q = tiles.register(v.store, scorer, True, ["preset", name, id(scorer)])
        return {
            "id": q.id,
            "variant": v.name,
            "retriever": "logistic",
            "probability": True,
            "score_range": [q.lo, q.hi],
            "tile_patches": v.store.n,
            "max_k": max_overlay_k,
        }

    @app.get("/api/heat/{qid}/{k}/{tx}/{ty}.png")
    def heat_tile(qid: str, k: int, tx: int, ty: int) -> Response:
        """One heatmap tile (v1 colours); immutable, so the browser caches it."""
        get(None)  # 503 while starting
        q = tiles.get(qid)
        if q is None:
            raise HTTPException(404, "unknown heatmap query (register it again)")
        if not 0 <= k <= MAX_K or tx < 0 or ty < 0:
            raise HTTPException(400, f"tile level must be 0..{MAX_K}")
        if k > max_overlay_k:
            raise HTTPException(404, f"overlay tiles stop at level {max_overlay_k} (zoom in)")
        headers = {"Cache-Control": "public, max-age=86400, immutable"}
        if not tiles.has_data(q.store, k, tx, ty):
            return Response(blank, media_type="image/png", headers=headers)
        return Response(_png(tiles.rgba(q, k, tx, ty)), media_type="image/png", headers=headers)

    @app.post("/api/topk")
    async def topk(req: TopKRequest) -> dict:
        return gated_answer(await gate.run(req.client_id, req.seq, lambda: topk_job(req)))

    def topk_job(req: TopKRequest) -> dict:
        t0 = time.perf_counter()
        v = get(req.variant)
        check_labels(
            v, [a.box for a in req.annotations] + [(q.gx, q.gy, q.gx, q.gy) for q in req.points]
        )
        p, zoom = v.store.schema.patch_size, v.store.schema.zoom
        r = PrototypeRetriever(v.store, neg_weight=req.neg_weight)
        q = make_query(v, r, req.points, req.annotations)
        hits = r.search_all(q, k=req.k)
        out = []
        for h in hits:
            gx, gy = h.px * p + p / 2, h.py * p + p / 2
            lon, lat = global_px_to_lonlat(gx, gy, zoom)
            out.append({"gx": gx, "gy": gy, "lon": lon, "lat": lat, "score": h.score})
        return {
            "hits": out,
            "latency_ms": (time.perf_counter() - t0) * 1000,
            "n_blocks": len(v.store),
            "variant": v.name,
        }

    def trained_finder(v: Variant, req: DiscoverRequest, force: bool = False):
        """The classifier for these labels from the variant's cache (one training per label set:
        the following heat query hits the same entry), or ``None`` when quick match runs."""
        anns = [a for a in req.annotations if a.label in ("pos", "neg")]
        if not force and resolve_retriever(req.params, req.annotations)[0] != "logistic":
            return None
        return v.classifier(anns, req.params)

    @app.post("/api/discover")
    async def discover_endpoint(req: DiscoverRequest) -> dict:
        """Stateless retrieval round: labels in, ranked candidates out (the session lives client-side)."""
        return gated_answer(await gate.run(req.client_id, req.seq, lambda: discover_job(req)))

    def discover_job(req: DiscoverRequest) -> dict:
        v = get(req.variant)
        check_labels(v, [a.box for a in req.annotations])
        try:
            if not any(a.label == "pos" for a in req.annotations):
                raise ValueError("at least one positive annotation is required")
            cached = v.has_classifier(req.annotations, req.params)
            t_train = time.perf_counter()
            scorer = trained_finder(v, req)
            train_ms = (time.perf_counter() - t_train) * 1000
            res = discover(v.store, req.annotations, req.params, index=req.index, scorer=scorer)
            if scorer is not None:  # time spent training in this request (0 on a cache hit)
                res.iteration.info.update(train_ms=train_ms, trained=not cached)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except LookupError as e:
            raise HTTPException(422, f"{e} (select inside the extracted area)") from e
        return {
            "candidates": [c.to_dict() for c in res.candidates],
            "iteration": res.iteration.model_dump(mode="json"),
            "n_raw": res.n_raw,
            "variant": v.name,
        }

    @app.post("/api/compare")
    async def compare_endpoint(req: DiscoverRequest) -> dict:
        """Prototype and classifier on the same labels, side by side, with agreement metrics."""
        return gated_answer(await gate.run(req.client_id, req.seq, lambda: compare_job(req)))

    def compare_job(req: DiscoverRequest) -> dict:
        v = get(req.variant)
        check_labels(v, [a.box for a in req.annotations])
        try:
            if not any(a.label == "pos" for a in req.annotations):
                raise ValueError("at least one positive annotation is required")
            cmp = compare(
                v.store, req.annotations, req.params, scorer=trained_finder(v, req, force=True)
            )
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except LookupError as e:
            raise HTTPException(422, f"{e} (select inside the extracted area)") from e

        def part(r) -> dict:
            return {
                "candidates": [c.to_dict() for c in r.candidates],
                "iteration": r.iteration.model_dump(mode="json"),
                "n_raw": r.n_raw,
            }

        return {
            "prototype": part(cmp.prototype),
            "logistic": part(cmp.logistic),
            "pairs": [list(p) for p in cmp.pairs],
            "agreement": {str(k): v for k, v in cmp.agreement.items()},
            "rank_correlation": cmp.rank_correlation,
            "variant": v.name,
        }

    # --- preset classes (read-only; trained when a store is served) -------------------------------
    @app.get("/api/presets")
    def list_presets(variant: str | None = None) -> list[dict]:
        v = holder.current(variant)
        return presets.available(v) if v is not None else []

    @app.get("/api/presets/{name}")
    def get_preset(name: str, variant: str | None = None) -> dict:
        """The preset's labels on the served store ("Use as starting point" copies them)."""
        v = get(variant)
        try:
            return presets.session(name, v).model_dump(mode="json")
        except KeyError:
            raise HTTPException(404, f"unknown preset {name!r}") from None

    @app.post("/api/presets/{name}/discover")
    async def preset_discover(name: str, req: PresetDiscoverRequest) -> dict:
        """A discovery round with the preset classifier trained at startup (no training here)."""

        def job() -> dict:
            v = get(req.variant)
            t0 = time.perf_counter()
            try:
                res = presets.discover(name, v)
            except KeyError:
                raise HTTPException(404, f"unknown preset {name!r}") from None
            return {
                "name": name,
                "candidates": [c.to_dict() for c in res.candidates],
                "n_candidates": len(res.candidates),
                "ms": round((time.perf_counter() - t0) * 1000, 1),
                "iteration": res.iteration.model_dump(mode="json"),
                "n_raw": res.n_raw,
                "variant": v.name,
            }

        return gated_answer(await gate.run(req.client_id, req.seq, job))

    # --- session rule: the same check for browser-stored, imported and SQLite sessions -----------
    def check_one(s: Session) -> dict:
        v = get(None)
        if len(s.annotations) > MAX_LABELS:
            raise HTTPException(422, f"too many labels ({len(s.annotations)} > {MAX_LABELS})")
        checked, status = check_compatibility(s, v.store.schema)
        return {"status": status, "session": checked.model_dump(mode="json")}

    @app.post("/api/sessions/check")
    def check_sessions(body: Session | list[Session]) -> dict:
        """One session → ``{status, session}`` (409 on a zoom mismatch). A list ("Import all") →
        ``{results: [...]}``, where a refused session is ``{status: "refused", detail}``."""
        if isinstance(body, Session):
            try:
                return check_one(body)
            except SessionMismatchError as e:
                raise HTTPException(409, str(e)) from e
        if len(body) > MAX_IMPORT_SESSIONS:
            raise HTTPException(
                422, f"too many sessions ({len(body)} > {MAX_IMPORT_SESSIONS}) in one import"
            )
        results = []
        for s in body:
            try:
                results.append(check_one(s))
            except SessionMismatchError as e:
                results.append({"status": "refused", "detail": str(e), "name": s.name})
        return {"results": results}

    # optional local persistence (SQLite); the Space keeps sessions in the browser
    if sessions is not None:

        @app.get("/api/sessions")
        def list_sessions() -> list[dict]:
            return [i.model_dump() for i in sessions.list_sessions()]

        @app.get("/api/sessions/{session_id}")
        def get_session(session_id: str) -> dict:
            s = sessions.get_session(session_id)
            if s is None:
                raise HTTPException(404, "unknown session")
            return s.model_dump(mode="json")

        @app.put("/api/sessions/{session_id}")
        def put_session(session_id: str, session: Session) -> dict:
            if session.id != session_id:
                raise HTTPException(422, "session id mismatch")
            sessions.save_session(session)
            return {"ok": True}

        @app.delete("/api/sessions/{session_id}")
        def delete_session(session_id: str) -> dict:
            sessions.delete_session(session_id)
            return {"ok": True}

    sd = static_dir or REPO_ROOT / "static"
    if sd.exists():
        app.mount("/static", StaticFiles(directory=str(sd), follow_symlink=True), name="static")

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/static/v2/index.html")

    return app
