# v1 → v2 migration

v1 (`marco-willi/sat-finder`, ~1.7 k lines) is imported **unchanged in behaviour** as the legacy
subpackage `satfinder.v1` (only paths adapted, see below). It is a reference and regression
baseline; v2 modules are written next to it and replace it step by step.

## What was changed in the v1 copy
| File | Change |
|---|---|
| `v1/config.py` | `REPO_ROOT`/`ASSETS_DIR` from `satfinder.config` (assets in `data/v1_assets`, persistent); Vienna re-added to `CITIES` (v1 dropped it from the selection, but its assets exist; dims 5888×7168, grid 368×448); stale Docker `/app` logic removed |
| `v1/similarity.py`, `v1/features.py` | `models.yaml` now read from `configs/v1/models.yaml` |
| `v1/api.py` | `StaticFiles(..., follow_symlink=True)` so viewer tiles can be symlinks into `data/` |
| `scripts/v1/*` | imports → `satfinder.v1.*`. `compute_similarity_matrix.py` is stale in v1 itself (imports a non-existent `SimilarityEngine`) |
| viewer | `static/viewer.html` copied; `static/js/openseadragon.min.js` copied (gitignored); `static/tiles_*` are symlinks to `data/v1_static/*` (gitignored); Vienna DeepZoom tiles generated with `scripts/make_dzi.py` |

## Smoke test result (Step 0.2)
v1 runs on Python 3.14 / Gradio 6 / torch 2.15: `/api/health`, viewer, OpenSeadragon, DeepZoom tiles
for both cities and `/` (Gradio) respond; `compute_similarity` + heatmap work on Vienna
(448×368×1024) and Graz (432×416×1024). The browser click→heatmap flow was **not** exercised
(no headless browser here); try it at http://localhost:7860 via `uv run python scripts/v1/app.py`.

## Per-module decision
| v1 module | Decision | v2 target / reason |
|---|---|---|
| `features.py` (`DINOBackbone`, timm `forward_features`, drop prefix tokens, `dynamic_img_size`) | **keep, move** | `features/extract.py`; keep model call, drop v1's logging spam and the bilinear "patch count mismatch" fallback (hides bugs) |
| `dataset.py` (`ImageTileDataset`: 512 px non-overlapping tiles, zero-padded) | **rewrite** | no context margin → border artefacts every 32 patches; v2 uses overlapping blocks cropped to the valid centre (Step 0.4) |
| `precompute.py` (whole-image → one `.npz`, float32) | **rewrite** | v2: per-block fp16 chunks + manifest; keep `load_precomputed_embeddings` only for the v1 regression test |
| `similarity.py` (`pos − 0.5·neg` prototype from the *single clicked patch*, min–max normalised heatmap, whole array in RAM) | **rewrite** | `retrieval/prototypes.py`: chunk-wise, box aggregation (Step 1.1), keep the formula as baseline. NB the per-map min–max normalisation makes scores incomparable across queries, so v2 keeps raw cosine and normalises only for display |
| `config.py` (`CITIES` dict with pixel dims) | **rewrite** | `config.py` + `configs/regions/*.yaml` (bbox, zoom, source) |
| `visualization.py` (heatmap → base64 PNG) | **keep, adapt** | viewport-only heatmaps (Step 0.5) |
| `state.py`, `ui/*`, `api.py`, `static/viewer.html` | **keep initially** | UI/viewer reused; pixel coordinates → geo/block coordinates in Step 0.5; gallery/batch review added in Phase 1 |
| `scripts/download_vienna_*.py` | **rewrite** | `imagery/wmts.py`: layer pinned to `lb2024`, polite + resumable, manifest |
| `scripts/download_graz_data.py` | **defer** | Graz add-on (Step 5.4); source is basemap.at |
| `Dockerfile`, `.hfignore`, `requirements.txt`, `HF_SPACES.md` | **adapt later** | Step 0.6 / Phase 5 |

## v1 documentation errors found
- README: "~2.5 m/pixel" — wrong; zoom 18 at 48.2°N is ≈ 0.40 m/px (5888×7168 px = 23×28 WMTS tiles).
- README: "384-d after projection" — the stored embeddings are 1024-d float32.
- Graz attribution: README credits Graz OGD; the code downloads from basemap.at.
- Vienna layer `lb` now serves Orthofoto 2025, not 2024.
- Current v1 demo is Graz-only (commit "Remove Vienna from city selection (Graz only)").

## v1 decision (Q5) — open, for the author

Criteria (design `docs/designs/publish_demo.md`, G6): v2 matches or beats v1 on v1's regions, and
covers every v1 feature. Status on 2026-12-02:

| v1 feature (Gradio app, `src/satfinder/v1/ui/controls.py`) | v2 |
| --- | --- |
| Click positive / negative points ("point type" radio) | ✓ Like / Not toggle, Shift+click flips once; plus boxes (Alt-drag) and gallery labels |
| Find Similar | ✓ automatic after every label, plus the "Find similar" button |
| Heatmap on/off, opacity slider | ✓ overlay checkbox and opacity (zoomed-out views hide it to keep tiles fast) |
| Show DINO grid | ✓ Advanced → patch grid |
| Clear Points | ✓ "Clear examples" |
| City selector (Vienna / Graz) | **partly**: Vienna only on the Space; Graz runs locally (`configs/regions/graz_central*.yaml`), dropped from the demo for now (decision 16) |
| Download View (screenshot) | **✗ missing**; classes can be exported as JSON instead |
| Model selection (`configs/v1/models.yaml`: ImageNet/satellite DINOv3 sizes) | **✗ by design**: one frozen satellite store (switching models means another 23 GB extraction) |
| — | v2 only: all of Vienna instead of one 2.4 × 2.9 km image, candidate gallery with batch labels, trained finder, presets, named classes with export/import, evaluation against FMZK |

**Quality on v1's own region** (`vienna_central_v1`): not measured. The design asks for one-click and
trained-finder numbers there on the summer store (Phase 5), which does not exist yet. v1 has no
evaluation of its own, so a like-for-like number needs v1's single-patch prototype run on the FMZK
labels of that region (the v1 copy in `satfinder.v1` can do that on `data/v1_assets`).

**Recommendation:** archive v1 with a pointer to v2. v2 covers every v1 interaction except the
screenshot button and the model choice, and runs at city scale; the quality comparison can be added
when Phase 5 runs. Merging would bring back Gradio and v1's per-city pixel arrays, which v2 replaced.

Checklist once decided (done in the v1 repository, not from here):
- [ ] tag `v1-final` in `github.com/marco-willi/sat-finder` (the Space already has a `v1-final` tag, step 7a.3)
- [ ] v1 README: a pointer to v2 and the Space, marked archived
- [ ] archive the GitHub repository (or merge, if decided otherwise)
