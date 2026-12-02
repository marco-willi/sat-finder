# Phase 1 — results (interactive object discovery)

The core loop works end to end on the inner-city pilot embeddings: select examples → retrieve →
candidate gallery → batch review → updated candidates → persisted sessions. (Run `make serve`, open
`http://localhost:7860/static/v2/index.html`.)

## What exists
| Step | Deliverable | Where |
|---|---|---|
| 1.1 | Box/point/patch-set → prototype (overlap-weighted mean of unit embeddings) | `features/aggregate.py` |
| 1.2 | `ProposalEngine` protocol + sparse 8-connected-components engine | `proposals/base.py`, `components.py`, `PrototypeRetriever.scan` |
| 1.3 | Rank, exclude labelled locations, spatial NMS | `proposals/nms.py` |
| 1.4 | Session model, SQLite store (migrations v1→v3), memory store, JSON export/import | `annotations/` |
| 1.5 | Stateless `discover()` + stateful `DiscoverySession` | `app/session_service.py` |
| 1.6 | `/api/discover`, `/api/sessions`, viewer with gallery + batch review | `app/api.py`, `static/v2/index.html` |

## Design decisions
- **Prototype of an example.** Click = the patch under it (as in v1). Box = overlap-weighted mean of
  the *unit-normalised* patch embeddings (so large-norm patches cannot dominate), renormalised;
  patches without features are ignored. Boxes wider than 64 patches are subsampled on a regular grid.
- **Labelled candidates use their hit patches, not their bounding box.** A candidate is an
  irregular region (a diagonal canal's bbox is mostly background), so `Annotation.patches` carries up
  to 400 evenly subsampled hit patches and the prototype is built from exactly those. (Found during
  the browser test: bbox-based labelling polluted the prototype and failed on huge candidates.)
- **Candidates from sparse hits.** `PrototypeRetriever.scan` streams all blocks, keeps patches with
  cosine ≥ `min_score` (capped at 200 k, reporting the threshold actually applied), and components
  are found on the *sparse* set with `scipy.sparse.csgraph`: they cross tile and block borders
  naturally and cost scales with the number of hits, not the size of the city.
- **Exclusion uses the tight hit region**, not the padded display box, for *all* labels (positive,
  negative, uncertain), so a labelled object never reappears and a neighbour is not hidden by padding.
  Uncertain labels hide a candidate but do not shape the query (Phase 2 will use them for active learning).
- **The server is stateless.** `/api/discover` takes the labels and returns candidates; the session
  lives in the browser (localStorage) with JSON export/import. `--sessions <db>` additionally mirrors
  sessions to SQLite for local use (decision 7: per-user, no shared server state).
- **Labels and predictions are separate** (`annotations` vs `iterations` tables); each iteration
  stores params, counts, the threshold applied and the candidate list.
- **Crops are drawn client-side** from the same WMTS tiles as the map (canvas), so the Space needs no
  tile storage and no outbound requests from the server.

## Measurements (pilot store, 56 blocks / 0.92 M patches, raw fp16 1024-d)
| | |
|---|---|
| `discover`, blocks preloaded in RAM, BLAS limited to 1–2 threads | 0.8–1.0 s (1.4–3.2 s in the lean app on 2 pinned cores) |
| `discover`, memory-mapped, page cache cold (this container has ~1 GB free cache) | 10–28 s (disk-bound) |
| `discover` with default 20 BLAS threads (oversubscribed) | 2.8 s vs 1.0 s with 1–2 threads |
| components / NMS / session handling | < 10 ms |
| Lean runtime venv | 203 MB (scipy adds ~110 MB; still no torch) |

Why preload: small matmuls (one query × 16 k × 1024) are fastest with 1–2 BLAS threads, and the
store (1.9 GB) does not stay in this container's page cache. `make serve` preloads; the entry points
cap the BLAS threads. All-Vienna raw would not fit in RAM → Phase B.

## Verification
- 120 tests. The key one is the scripted loop with synthetic ground truth (`tests/app/test_session_service.py`):
  a confuser class (cos 0.8 to the seed) initially outranks hard true positives (cos 0.7); after
  labelling three confusers negative and one hard positive, average precision increases, the
  confusers fall below the threshold, and labelled candidates never reappear.
- Properties tested: no two returned candidates within the NMS radius; components crossing block and
  tile borders stay one candidate; chunk-wise `scan` equals whole-array thresholding; migrations from
  a v1 database; imported copies of a session may reuse annotation ids.
- **Browser end-to-end** (`scripts/e2e_ui.py`, headless Chromium, real pilot data): click + Alt-drag
  examples on the Donaukanal → 41 candidates (gallery crops all drawn) → 3 positives, auto re-run
  (labelled ids do not reappear) → 2 negatives → reload restores the session → server mirror holds
  the same session → export/import → a bad file is rejected.

## Deviations from the plan
1. **No Gradio** (again): the gallery is part of the custom OpenSeadragon page. A Gradio gallery next
   to an iframe map could not share selection/hover state with the map, and it would add a heavy
   dependency to the lean runtime.
2. **`scipy`** joined the online runtime (sparse connected components); an in-house union-find would
   remove it if the runtime size ever matters.
3. **Session persistence is browser-first.** SQLite exists and is exposed (`/api/sessions`), but the UI
   uses localStorage as the source of truth and mirrors to the server only when it is enabled.
4. `Annotation.patches` and migration v2/v3 were not in the plan (see above).

## Known limitations
- Touching objects merge into one candidate and objects with a gap split (documented in the tests);
  large merged components (a whole canal) are labelled as one example. The `max_area` parameter drops
  components above 2000 patches by default.
- Candidate crops are capped at 768 px, so very large candidates are cut off in the gallery.
- A single seed gives only the embedding of one patch (v1 behaviour); several examples or boxes are
  more robust. Phase 2 adds a trained classifier and active-learning selection modes.
- The heatmap is refused (HTTP 413) for views wider than 640 patches; the viewer then asks to zoom in.
- Candidate ranking uses the `max` patch score by default; `mean`/`sum` are available per session.
