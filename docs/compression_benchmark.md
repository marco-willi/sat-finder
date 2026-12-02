# Phase B — Embedding compression benchmark

**Decision: ship `pca256_int8`** (PCA 1024→256 on unit-normalised, mean-centred features, then INT8 per
dimension). For all of Vienna it is ≈ 2.7 GB and ≈ 3 s per query on 2 cores. That is inside the ≲ 3 GB
deployed-data budget and the < 5 s latency target. Its classifier AP is within 2–6 % of the raw fp16
embeddings. Recorded in `configs/deploy.yaml`, with fallbacks `pca512_int8` (quality) and `pca128_int8`
(size).

Date: 2026-11-04 · Data: Vienna Orthofoto 2024 (`lb2024`, z18) · Backbone `vit_large_patch16_dinov3.sat493m`,
window 512 / core 256 · Raw reference store: all Vienna, 715 blocks, 23 GB.

## Setup

- **Evaluation set** (`data/eval/pilot/`, built by `scripts/build_eval_dataset.py`): Vienna FMZK open data
  (CC BY 4.0) rasterised onto the patch grid of the inner-city pilot (832×800 patches). The west part is
  train, the east part is test, with a 16-patch gutter between them. There are 260,000 test patches.
  Patch labels: positive if ≥ 30 % covered, negative if ≤ 5 %, ignored otherwise.
- **Categories:** `water_body`, `sport_field` and `tram_track`. `swimming_pool` is reported but **not
  evaluable**: most FMZK pools are not visible as water in the spring 2024 imagery (only 13–17 of 89 show
  pool-blue pixels), and every variant scores AP ≈ 0.001–0.01.
- **Codec fitting:** every codec is fitted on one shared sample of 200,000 patches. The sample comes from
  the 687 all-Vienna blocks (of 715) that do not overlap the test area. `codec.json["fit"]` records this
  (provenance). Compressed copies were built for the 56 blocks of the evaluation grid.
- **Hardware for timings:** 2 pinned cores (`taskset -c 0,1`, BLAS threads = 2), to mimic HF CPU Basic.
  Each store was preloaded and timed on the same 56 blocks (917,504 patches). Times are scaled linearly to
  all of Vienna (10.42 M patches).

## Results

### Size, reconstruction, speed (B.2, B.4)

| variant | B/patch | all Vienna | recon. cos (mean / p1) | PCA expl. var. | proto query, all Vienna | clf scan, all Vienna |
|---|---|---|---|---|---|---|
| `fp16_1024` (raw) | 2048 | 21.3 GB | 1 / 1 | – | 9.7 s | 10.2 s |
| `int8_1024` | 1024 | 10.7 GB | 1.000 / 1.000 | – | 18.1 s | 16.7 s |
| `pca512_int8` | 512 | 5.3 GB | 0.984 / 0.972 | 0.952 | 9.5 s | 9.3 s |
| **`pca256_int8`** | **256** | **2.7 GB** | 0.960 / 0.924 | 0.874 | **2.8 s** | **3.1 s** |
| `pca128_int8` | 128 | 1.3 GB | 0.928 / 0.862 | 0.774 | 1.1 s | 1.6 s |
| `pca256_fp16` | 512 | 5.3 GB | 0.960 / 0.924 | 0.874 | 2.9 s | 3.5 s |
| `tq4_1024` | 514 | 5.4 GB | 0.995 / 0.993 | – | 41.6 s | 39.2 s |
| `pca256_tq4` | 130 | 1.3 GB | 0.957 / 0.921 | 0.874 | 8.4 s | 8.6 s |

Training the classifier takes 0.13–0.19 s for every variant. Resident memory is about the same as the
payload size (preloaded).

Not in the timing table: `int8v_1024` (recon. cos 0.9998), `tq3_1024` (0.982), `tq2_1024` (0.938).
Timings are p50; p95 is within about 10 %.

Observations:
- numpy has no fast INT8 or 4-bit maths, so search decodes every block first. **`int8_1024` is therefore
  slower than raw fp16, and TurboQuant (table-lookup decode) is 4× slower still.** TurboQuant matches raw
  quality almost perfectly, but it is ruled out for a CPU demo unless a fused decode+dot kernel is
  written.
- Above 256 dimensions, latency grows faster than the bytes do: `pca512_int8` takes 3.3× as long as
  `pca256_int8` for 2× the data. This has not been profiled yet.

### Agreement with the raw ranking (B.5)

Setup: 20 prototype queries per category, each the mean of 3 train-area objects, scored over the test
area.

| variant | top-100 overlap with raw | AP water / sport / tram |
|---|---|---|
| `fp16_1024` | 1.00 | 0.079 / 0.254 / 0.051 |
| `int8_1024`, `int8v_1024` | 0.99 | 0.079 / 0.254 / 0.051 |
| `tq4_1024` / `tq3_1024` / `tq2_1024` | 0.94–0.96 / 0.88–0.92 / 0.77–0.85 | ≈ raw |
| `pca512/256/128_int8`, `pca256_tq4` | 0.65–0.81 | 0.134–0.140 / 0.275–0.293 / 0.057–0.058 |
| `center1024_fp16` (diagnostic: centred raw) | 0.66–0.80 | 0.142 / 0.290 / 0.058 |
| `pca256u_fp16` (diagnostic: PCA, no centring) | 0.86–0.90 | 0.082 / 0.259 / 0.051 |

**The PCA variants disagree with raw because PCA mean-centres, and centring *improves* retrieval.** The
two diagnostic rows show this: centred raw ≈ PCA, while uncentred PCA ≈ raw. Raw DINOv3 features share a
large common component (a random patch already has cosine ≈ 0.4 to a prototype). Removing it raises
prototype AP up to 1.8× for water. Measured against raw, PCA loses only a little.

Two-stage search (compressed top-N, then rescored with raw embeddings) never beats scoring with the raw
embeddings directly, as the fixed metric requires. With N = 10,000 it recovers the raw numbers, but those
raw numbers are lower than the centred compressed variants on their own.

### Annotation efficiency (B.6)

Setup:
- Positives: n random train-area objects.
- Negatives: n explicit 3×3 background windows, plus 4,000 random background patches drawn from the
  **same 28 train-side blocks for every variant**.
- Classifier: the Phase 2 logistic retriever.
- 10 seeds. The ± sd values are wide for small n.

AP of the classifier, mean over seeds:

| variant | water n=5 | water n=20 | sport n=5 | sport n=20 | sport n=50 | tram n=20 | tram n=50 |
|---|---|---|---|---|---|---|---|
| `fp16_1024` | 0.807 | 0.809 | 0.377 | 0.456 | 0.504 | 0.135 | 0.145 |
| `center1024_fp16` | 0.810 | 0.817 | 0.380 | 0.460 | 0.497 | 0.145 | 0.161 |
| `int8_1024` | 0.807 | 0.809 | 0.377 | 0.456 | 0.503 | 0.135 | 0.145 |
| `tq4_1024` | 0.806 | 0.809 | 0.376 | 0.455 | 0.504 | 0.136 | 0.146 |
| `pca512_int8` | 0.804 | 0.805 | 0.379 | 0.455 | 0.490 | 0.143 | 0.157 |
| **`pca256_int8`** | 0.801 | 0.791 | 0.366 | 0.427 | 0.466 | 0.134 | 0.143 |
| `pca256_tq4` | 0.800 | 0.788 | 0.366 | 0.425 | 0.467 | 0.128 | 0.137 |
| `pca128_int8` | 0.797 | 0.783 | 0.350 | 0.385 | 0.437 | 0.118 | 0.124 |
| `pca256_int8` + raw rerank (top 10k) | 0.765 | 0.765 | 0.347 | 0.427 | 0.478 | 0.121 | 0.130 |

- The classifier beats the prototype by a wide margin (water n=20: 0.81 vs 0.21 raw / 0.32 centred).
  Centring helps the prototype much more than the classifier, because the classifier's bias absorbs most
  of the shared component.
- `pca256_int8` costs 2 % (water) to 6 % (sport fields, n=20) relative AP compared with raw. The gap is
  smaller than the seed-to-seed sd at n ≤ 5 and about 1 sd at n = 20–50 for sport fields.
  `pca128_int8` costs 3–15 %.
- "Train on compressed, rerank with raw" is **not** worth it here. Rescoring the compressed top-10,000
  with a raw classifier is never better than the raw classifier alone, and on water and tram tracks it is
  worse than `pca256_int8` alone.

## Decision and fallbacks (B.7)

- **Ship `pca256_int8`.** It is the only variant that met both the size budget (2.7 GB) and the latency
  target (≈ 3 s) on 2 cores; after the B.8 follow-ups: 2.79 GB, ≈ 0.7–1.1 s per round. Its quality cost is small and stated above. No raw reranking in the Space.
- **Fallbacks:**
  - Quality: `pca512_int8` (≈ raw quality), but 5.3 GB and ≈ 9.5 s, so it needs the >256-d slowdown fixed.
  - Size: `pca128_int8`, or z17 / a restricted area (plan, Phase 5).
- **Not shipped:**
  - `int8_1024`, `tq*_1024`: too slow on CPU without a fused kernel; also too large.
  - Raw: 21 GB, does not fit 16 GB RAM.

## All-Vienna build (B.8)

The deploy store is all 715 blocks compressed with `pca256_int8`: 338 s on the CPU, built by
`make build-vienna`. It was measured with `make bench-discover`: the real `/api/discover` through the
FastAPI app, preloaded, 2 pinned cores, 2 BLAS threads, 10 random seeds anywhere in Vienna.

| | first build | after the follow-ups (current) |
|---|---|---|
| store on disk | 3.05 GB (edge blocks full-size) | **2.79 GB** (104 edge blocks cropped to their valid tiles) |
| preload (cold, from `/workspace`) | 44 s | 35 s |
| peak RSS | 3.3 GB | 3.0 GB (of 16 GB on CPU Basic) |
| discovery round, prototype (seed only), p50 / p95 | 3.85 / 4.96 s | **0.66 / 1.00 s** |
| discovery round, classifier (2 ✓ + 2 ✗), p50 / p95 | 3.95 / 5.12 s | **1.07 / 1.21 s** |

- **Latency** is now ≈ 4–6× inside the < 5 s target. The time had gone almost entirely into scanning:
  decode every int8 block to float32, multiply by the scale, cast again, dot product. Now the
  per-dimension int8 scale is folded into the query (`Int8.fold`), and the scan casts the int8 payload
  chunk by chunk straight into the product (`CodecStore.block_dots`). That is 7.5 → 0.8 ms per block on
  2 cores. Two worker threads per process made it *slower* (2.3 s for all Vienna) because of BLAS
  oversubscription, so the scan stays single-threaded. The classifier round is 0.4 s slower than the
  prototype round because of training (4,000 background patches gathered and decoded).
- **Size:** edge blocks are cropped to the bounding rectangle of their valid tiles (`"crop"` in
  `blocks.jsonl`; the `.invn` sidecar stays full-size). That brings the store from 3.05 to 2.79 GB,
  within the ≈ 3 GB working budget. A fully sparse per-tile layout would reach 2.67 GB, not worth the
  extra complexity.
- **Search across the city:** a seed on an athletics track in Donaustadt returned sports grounds, football
  pitches, golf greens, a baseball diamond and tennis courts from all over Vienna (lat 48.13–48.30, lon
  16.27–16.52). That is far beyond the pilot area.
- **Session export/import:** reproduces the candidates exactly
  (`tests/app/test_api_discover.py::test_exported_session_reimports_and_reproduces_its_candidates`).

## Follow-ups

Done (2026-11-04):
1. **Centred search space for raw stores.** `scripts/fit_center.py` writes `center.npy` (the mean unit
   vector of the 200k-patch fit sample from the 687 blocks outside the pilot test area; `|m|` = 0.437) and
   `center.json` (provenance). With a centre, every entry point uses `û = (u − m)/‖u − m‖`: aggregation,
   classifier training, heatmap windows and the scan (`FeatureStore.unit_vectors` / `unit_dots`). The scan
   computes it in the same single pass from `x · [w, m]`, using `‖u − m‖² = 1 − 2u·m + ‖m‖²`. Check:
   the centred raw store reproduces `center1024_fp16` exactly (AP 0.142 / 0.290 / 0.058, top-100
   overlap 1.00). The PCA stores (the deployment store) are already centred and have no centre file.
   **Note:** since the raw all-Vienna store now has a centre, rerunning the benchmarks reports *centred*
   numbers for `fp16_1024`. The uncentred numbers in the tables above need `scripts/fit_center.py --remove`.
2. **Faster scan** and 3. **cropped edge blocks**: see B.8 above.

Open:
4. Profile the remaining >256-d slowdown (`pca512_int8`), now that the int8 path no longer decodes.
5. The quality conclusions come from the inner-city pilot. B.8 checked city-wide search qualitatively
   only.

## Bugs found and fixed while benchmarking

- `eval/metrics.py`: items with non-finite scores were dropped from AP / P@k / R@k. This inflated every
  two-stage (rerank) number. Non-finite scores now mean "not retrieved", and a test covers it.
- `eval/harness.py`: the classifier background was sampled from each store's own blocks. That was all of
  Vienna for raw, but only the evaluation blocks (including the test area) for compressed stores. It is
  now the same train-side blocks for every variant.
- `scripts/bench_system.py`: blocks that were extracted twice were counted twice, which halved the
  measured bytes per patch.
- `features/compress.py`: codecs now record their fit provenance and refuse to reuse a stale fit.

## Reproduce

```bash
make extract REGION=vienna_full                    # or: uv run python -u scripts/extract_features.py vienna_full --boundary vienna
uv run python scripts/build_eval_dataset.py --areas pilot   # data/eval/pilot/
uv run python -u scripts/bench_retrieval.py --queries 20 --out retrieval        # also fits + builds all codecs
uv run python -u scripts/bench_classification.py --variants fp16_1024 center1024_fp16 int8_1024 \
    pca512_int8 pca256_int8 pca128_int8 tq4_1024 pca256_tq4 --seeds 10 \
    --rerank pca256_int8 pca256_tq4 --rerank-n 10000 --out classification     # ~65 min
uv run python -u scripts/bench_system.py --variants fp16_1024 int8_1024 pca512_int8 pca256_int8 \
    pca128_int8 pca256_fp16 tq4_1024 pca256_tq4 --queries 15 --out system      # run alone (timings)
```

Results are written to `data/eval/results/{retrieval,classification,system,reconstruction}.json`. The
reconstruction numbers came from a one-off scratch script; they are not yet part of a benchmark script.
