# Phase 0 — results

All six steps of Phase 0 are implemented and tested (`make tests`: 60 tests; plus 1 GPU regression test via `make tests-gpu`). This
page records what exists, what was measured and where reality deviated from the plan.

## What exists
| Step | Deliverable | Where |
|---|---|---|
| 0.1 | Skeleton, config, region configs, tooling, data-dir benchmark | `src/satfinder/config.py`, `configs/regions/`, `scripts/bench_io.py`, `docs/environment.md` |
| 0.2 | v1 imported as `satfinder.v1`, runs on Python 3.14 / Gradio 6 | `src/satfinder/v1/`, `scripts/v1/`, `docs/migration.md` |
| 0.3 | Geo maths, WMTS downloader, tile reader, city boundary, region CLI | `src/satfinder/imagery/`, `scripts/download_region.py` |
| 0.4 | Feature schema, windowed block extraction, store, v1 regression | `src/satfinder/features/`, `scripts/extract_features.py`, `scripts/regress_v1.py` |
| 0.5 | Chunk-wise prototype search, FastAPI backend, OpenSeadragon viewer | `src/satfinder/retrieval/`, `src/satfinder/app/`, `static/v2/index.html` |
| 0.6 | Lean runtime image (Dockerfile, untested build), 2-CPU simulation | `Dockerfile`, `app.py`, `pyproject.toml` |

## Data on disk (`/workspace/data`)
| What | Size | Notes |
|---|---|---|
| WMTS tiles `lb2024` z18, all Vienna (city boundary only) | 587 MB, 40,701 tiles, ~14 KB/tile | 0 missing/failed; downloaded in 32 min at 20 req/s |
| Boundary polygon (OGD `LANDESGRENZEOGD`) | 146 KB | official area 414.87 km² |
| Embeddings, inner-city pilot (`vienna_pilot_inner`) | 1.88 GB, 56 blocks, 0.92 M patches | fp16, 1024-d, finite, mean norm 5.8 |
| v1 assets (images, embeddings, Graz tiles) | 1.3 GB | regression reference only |

## Measurements
**Imagery.** `lb2024` z18 is the same imagery as v1's stored Vienna image (23×28 tiles =
5888×7168 px; grayscale correlation 0.99995, mean abs. diff 1.0 grey level = JPEG re-encoding).
v1's default layer `lb` now serves Orthofoto 2025, so the layer is pinned. GSD at 48.2°N = 0.398 m/px.

**All of Vienna** (computed from the boundary + tile store): 40,701 tiles → 715 blocks of 8×8
tiles → 10.42 M patches → raw fp16 21.3 GB (24.0 GB on disk with block padding at the city edge),
256-d int8 would be 2.7 GB. Same as the plan's budget table.

**Extraction regression vs v1** (v1's own Vienna image, GPU):
| Mode | cosine to v1 stored embeddings |
|---|---|
| v2, v1-exact (fp32, 512 px tiles, no context) | mean 1.0000, min 0.9999 |
| v2, bf16 autocast, same tiling | mean 1.0000, p1 0.9998, min 0.987 — bf16 is safe, 3.3× faster |
| v2, 128 px context (window 512 / core 256) | mean 0.954, **0.907 on v1 tile borders**, interior 0.957, min 0.47 |

So v1's 512 px tile borders really were artefacts, and DINOv3 features depend noticeably on context
and window position (relevant for the INSID3-style debiasing in Phase 3).

**Extraction speed** (RTX 4060 Laptop, bf16, window 512): GPU alone ≈ 18 windows/s = 3.6 s per
8×8-tile block; the pipelined extractor (tile read and block write overlapped) reaches 6.3 s/block
because tile I/O on the bind mount is slow (~10 ms per small file). Pilot: 56 blocks in ≈ 6 min.
All Vienna (715 blocks): ≈ 45–75 min, not yet run (it is Step B.8).

**Search on the pilot store, 2 CPU cores** (`taskset -c 0,1`, warm page cache):
| Operation | Latency |
|---|---|
| top-50 over all 56 blocks (0.92 M patches, raw fp16 1024-d) | 1.5 s (≈ 1.7 µs/patch → ≈ 18 s for all Vienna) |
| same, cold page cache (1.9 GB read from `/workspace` at ~80–150 MB/s) | 13–16 s |
| heatmap 128² / 256² / 512² patches | 55–70 ms / 170 ms / 790–890 ms |
| process RSS after queries | ≈ 1.9 GB (memory-mapped pages) |

Two optimisations were needed to get there: cosine chunks of 2048 rows instead of 65536 (10× on 2
cores; the big chunks thrash the cache) and precomputed inverse norms (`*.invn.npy` sidecars) so that
search is a plain dot product. Phase B (PCA/int8) is what should bring all-Vienna search to a few
seconds.

**Lean runtime.** `[project].dependencies` is the online runtime only: the demo venv is 93 MB
(no torch/timm/opencv/gradio) instead of 6.1 GB. `tests/test_online_imports.py` enforces it.

**Semantics sanity check.** Clicking in the middle of the Donaukanal highlights the whole canal
(including the narrow southern branch); clicking on a bridge highlights bridges, quay roads and
banks. An end-to-end browser run (headless Chromium: open → zoom → click → heatmap → shift-click
negative → top-50 → clear) passed.

## Deviations from the plan (and why)
1. **Windows `.venv` replaced.** `/workspace/.venv` had been created on the Windows host and was
   unusable in the Linux devcontainer. It was deleted and recreated with `uv sync`, together with a
   regenerated `uv.lock`; `gpu` is now the default torch group (single env).
2. **v1 lives in `satfinder.v1`** (legacy subpackage) because v1's `config.py`/`features.py` clash
   with v2 module names; v1 assets stay in `data/v1_assets`.
3. **No re-encoded mosaics.** Tiles (shared per layer/zoom) are the source of truth; blocks are
   composed on demand. Fewer files, no JPEG re-compression, regions overlap for free.
4. **Per-tile windows**: every 256 px tile is computed from a 512 px window (128 px real context),
   blocks are 8×8 tiles = 128×128 patches (32 MB fp16). Resume uses a *signature of the tiles
   present in a block's context ring*, so edge blocks are recomputed once neighbours arrive.
5. **Step 0.5 uses a plain FastAPI + OpenSeadragon page, not Gradio.** The basemap is streamed from
   the city's WMTS (CORS open) as a Web-Mercator pyramid, so viewer coordinates *are* global pixels
   and no tiles are hosted. The Gradio gallery (batch review) comes in Phase 1.6.
6. **Dependencies split**: base = online runtime, `offline` group = everything else (see above).
7. **No Docker in the devcontainer**, so the `Dockerfile` was *not built*. Its install line was
   verified by `uv sync --frozen --no-dev --no-default-groups` in a clean directory and the app was run
   from that venv on 2 pinned cores.
8. **All-Vienna extraction moved to B.8** (as in the plan's Phase B), only the pilot was extracted in Phase 0.

## Known issues / follow-ups
- Stored blocks at the city edge are full-size (padded with zeros): ~12 % extra disk. B.8 may store only valid tiles.
- `scripts/v1/compute_similarity_matrix.py` is stale in v1 itself (imports a non-existent class).
- The click→heatmap flow of the **legacy v1 Gradio UI** was not exercised in a browser (only its server side).
- In the e2e screenshot the positive marker looked orange rather than green (cosmetic, not investigated).
- Tile download has no resume of *partial* failures beyond re-running the same command (it is idempotent).
