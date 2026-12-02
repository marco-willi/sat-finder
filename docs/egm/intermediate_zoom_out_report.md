# Goldfish Review Report: Stage 8 Intermediate Zoom Out

**Target:** `/workspace/docs/designs/publish_demo.md` (`1-1577`, full file)

**Context:** The document has not changed since Stage 5. Stage 5 findings M1-M5 and N1-N6 (`/workspace/zoom_out_report.md`) are taken as still valid and are not repeated here. This stage checks the Stage 6 findings (`/workspace/comprehension_report.md`) and Stage 7 findings (`/workspace/critic_report.md`) against the simpler options proposed in Stage 5.

The reviewer checked these reuse claims against the code:
- `src/satfinder/app/heat_tiles.py:40-41, 91, 115-128`
- `src/satfinder/retrieval/linear.py:76, 98`
- `src/satfinder/features/store.py:79-99`
- `src/satfinder/features/codec_store.py:108-117`
- `scripts/bench_retrieval.py:44, 61, 79`
- `app.py:17-18, 27-43`

## Reviewer Status

| Reviewer | Status |
| --- | --- |
| `egm-zoom-out` | completed |

**Severity breakdown:** 0 Blocker, 8 Major, 3 Nit.

**Overall:** For most Stage 6/7 findings, the cheapest fix is to adopt the Stage 5 simplifications, not to add mitigations on top of the current design. That holds for these findings:
- cached-weight trust (Critic M-03)
- most of the security section (Critic M-09)
- the swap/overlay contract (Critic M-07)
- the swap wait (Critic N-07)
- the `fit_id` contradiction (Comprehension #1)
- the grid origin (Critic N-09)

Four items stay open under every Stage 5 option, but each has a smaller fix than the prior reports suggest:
- the G1 protocol
- DINOv3 licensing
- loader contention, if the swap is kept
- stale queued searches

## Prioritized Findings (Blockers -> Major -> Nits)

### F1. Measure Q7 first: the result decides whether Critic M-04, M-07 and N-07 exist - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:**
  * Lines 303-319, 342-346, 513-519
  * Lines 1047-1064 (`runtime.py`)
  * Lines 1312-1314 (the trial in 7a.3)
  * Lines 781-799 (phase plan)
* **Discrepancy Description:**
  * Critic M-04 (loader contention), M-07 (overlays in flight at the swap) and N-07 (the swap waits behind the queue) are all side effects of one design: a default store, a background load, and a swap.
  * Stage 5 M1 already proposed timing a blocking `snapshot_download` + preload on a private Space first.
  * If that load fits within 60 s, or a loading page is acceptable, all three findings go away. So does the preset-geometry half of Critic M-05, and Critic M-17 reduces to "phase `full` reached".
* **Rationale & Recommendation:**
  * Do not build the Critic M-04 mitigations before the Q7 numbers exist. Those mitigations are a chunked, yielding preload and a p95 gate during `loading`.
  * Fix the order in the phase plan:
    1. 7a.3 trial.
    2. Decide whether to keep the swap.
    3. Only then items 21, 22, 25 and the `loading`/`degraded` phases.
  * If the swap is kept, apply the minimal fixes in F2 and F3.

### F2. If the swap stays, Critic M-07 has a cheaper fix than versioned tile URLs plus a re-register status code - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:**
  * Lines 316-317, 1052-1054 (cache clearing at the swap)
  * Lines 1108-1109, 1114-1115 (query ids that include the store version)
  * Lines 1163-1165 (viewer re-fetches `/api/info`)
  * Line 1479 (test 55)
* **Discrepancy Description:**
  * The overlays in flight break because the design clears the `HeatTiles` cache at the swap.
  * A registered `HeatQuery` already holds its own `store` and trained `scorer` (`heat_tiles.py:40-41, 91, 122-128`). Tile handlers therefore never retrain, so the Critic's "retrains in the thread pool" case does not occur.
* **Rationale & Recommendation:**
  * Do not clear registered queries at the swap. Old overlays keep scoring the default-area store, which stays alive through their reference (about 50 MB).
  * Re-register the overlay when the viewer re-fetches `/api/info` on "All of Vienna loaded".
  * Drop the store version from query ids, and drop the cache clearing from item 25.
  * The heat-tile part of test 55 then only checks that new queries use the new store.

### F3. Loader contention (Critic M-04): measure it and lower the loader's priority instead of building a throttled loader - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** Lines 85 (G1), 310-318, 354-357, 1056-1061, 1566-1568
* **Discrepancy Description:** Critic M-04 names three costs that compete for CPU. None of them justifies new scheduling code for a window of about one minute:
  * The preset retrain is already removed by Stage 5 N2, and F5 removes the reason for it.
  * `snapshot_download` is mostly network and disk I/O.
  * The preload is a per-block array-copy loop (`codec_store.py:108-117`). It loads memory bandwidth more than BLAS.
* **Rationale & Recommendation:**
  * Run `bench_discover.py --url` (item 43) during `loading` as well as `full`.
  * Only if p95 misses its target during `loading`, lower the loader thread's OS priority. One call is enough.
  * State in G1 whether the 1.5 s target applies during `loading`. This also closes part of Stage 5 M3.

### F4. Dropping the cached client `model` (Stage 5 M2) removes Critic M-03, M-02 and M-20 without a new fingerprint - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:**
  * Line 265 (the incorrect "new store id" claim)
  * Lines 414-453, 421-436, 619-627
  * Lines 1012-1017 (`fit_id`, `block_set_id`)
  * Lines 1023-1026, 1095-1096, 1102, 1245
  * Lines 1450-1457 (test 53), 1491-1492 (test 56)
* **Discrepancy Description:**
  * Critic M-03 exists only because the server accepts weights from the client. M-03 covers forgeable hashes, unvalidated `w`, and a result-cache key that omits the weights.
  * The server already caches classifiers per label set (`Variant.clf_cache`, `api.py:117-143`), and a retrain takes 0.2-0.5 s.
  * Without the client `model`, these become unnecessary:
    * `fit_id`, `background_id` and `labels_hash`
    * the test that the cached classifier equals a retrain
    * the forgery analysis
    * the shared-cache poisoning case
  * Comprehension #1 is left as a wording error. L265 ("A later refit means a new store id") contradicts L1015-1016 and the plan (L77).
* **Rationale & Recommendation:**
  * Make stage 2 a class list over labels only.
  * Reword L265. The freeze is guaranteed by the Dataset revision pin (L292, L745-747) together with the existing `fit` provenance refusal in `compress_store.py`.
  * At L1245 and in test 55, compare the copied `codec.json`/`codec_state.npz` bytes instead of a `fit_id`.
  * Add a fingerprint only if Graz transfer (L767-769) returns.

### F5. Ship one fixed city-wide background sample instead of `background_blocks = default_blocks` - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:**
  * Lines 308, 315, 334-341, 449-453, 523-525, 996-997, 1072-1074
  * Lines 1131-1132 (`make_preset.py` box rule)
  * Lines 1436-1440 (test 51), 1500-1502 (test 57)
* **Discrepancy Description:**
  * Presets draw negatives from the roughly 8 km² default area so that they stay identical across the swap. Those negatives do not represent the city, yet the presets are scored city-wide and in four other areas (Critic M-05).
  * Visitor classes draw from the whole served store, so they change once at the swap (L339-341). That change needs:
    * an announcement
    * a `background_id`
    * a cache miss
    * three equality tests between the subset and full stores
* **Rationale & Recommendation:**
  * At freeze time, pick about 4000 patch vectors once. Spread them city-wide and keep them outside all test areas. Store them as a small file (about 1-4 MB) next to the default store, and use the sample for both presets and visitor classes.
  * Classifiers then no longer change at the swap. This removes:
    * `background_id`
    * the visitor-class announcement
    * the preset retrain (Stage 5 N2, Critic M-04)
  * The new sample also fixes the negative-coverage half of Critic M-05.
  * The code change is the same size as the planned `background_blocks` parameter.
  * The other half of M-05 (preset boxes must lie inside `default_blocks`) is already enforced by `make_preset.py` (L1131-1132). The spec only needs to state that rule.

### F6. Stage 5 M4 does not fully cover CUJ 2: use "drop when superseded" at dequeue, not cooperative cancellation - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:**
  * Lines 174-175, 185, 361-365, 479-485, 520-522
  * Lines 1002-1007, 1036-1043
  * Lines 1442-1448 (test 52)
* **Discrepancy Description:**
  * A browser `AbortController` (Stage 5 M4) only closes the HTTP request.
  * With one worker and one queue slot, the stale request still runs or still holds the waiting slot. The newest request then waits or gets a 503.
  * The full design is expensive and still cannot interrupt training. It uses `should_stop` through `scan_store` and `session_service`, a 409, and per-client tokens.
* **Rationale & Recommendation:**
  * The gate records `latest[client_id]`. When a job reaches the front of the queue, skip it if the same client has a newer seq.
  * A stale job that is already running finishes. The cost is at most one round.
  * Drop item 18, the `should_stop` arguments in item 20, test 52, and the 409 path.

### F7. The G1 accuracy gate is not removed by any Stage 5 option: split it into an offline gate and a Space gate, and reuse the existing harness - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Related findings:** Critic M-01, M-15; Comprehension #2, #3
* **Affected Scope:**
  * Lines 76-91 (G1)
  * Lines 145-150, 275-277, 940-945
  * Lines 1133-1134 (`make_preset.py` P@12)
  * Lines 1333-1339 (`e2e_ui.py` card check and fallback)
  * Lines 1562-1569
* **Discrepancy Description:**
  * Accuracy is a property of the frozen store and the deterministic numpy path. Measuring it "on the real hardware" (L76) adds nothing.
  * The e2e pinned-boxes fallback (L1335-1336) is a second ground-truth mechanism.
  * Step 5.5 relies on a "preset-style classifier" that does not exist until 7b.1 (Comprehension #3).
  * The existing harness already covers most of this:
    * `bench_retrieval.py` builds seeded queries from labelled objects, but reports P@100, not P@10.
    * `bench_classification.py` already sweeps the number of labels.
* **Rationale & Recommendation:**
  * Define G1 as two gates:
    * **(a) Offline gate, step 5.5.**
      * Metric: median P@10 over the harness's seeded visible-pool queries.
      * Pass: at least 0.7 in at least 3 of 4 areas.
      * Hit: `swimming_pool_visible`.
      * Changes: add P@10 to `bench_retrieval.py`. Use `bench_classification.py` at n = 2+2 in place of the "preset-style" classifier.
    * **(b) Space gate.** Timings and the scripted path only.
  * Make the showcase 8/12 check a hard check at build time in `make_preset.py`.
  * Drop the pinned-boxes fallback.
  * This resolves Critic M-15.

### F8. DINOv3 licensing (Critic M-08) is not avoided by any simplification - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** Lines 220-221, 292, 742-744, 1251-1252
* **Discrepancy Description:**
  * Item 35 creates a public Dataset with a "CC BY 4.0" card. That declares a licence for DINOv3-derived features before the model's terms have been checked.
  * Baking the store into the image (an option raised under Stage 5 M1) does not help: a public Space repo redistributes the same bytes.
* **Rationale & Recommendation:**
  * Before 7b.2, check the DINOv3 terms for redistributing model outputs.
  * If the terms are restrictive, the fix is small: make the Dataset private and pass an `HF_TOKEN` Space secret to the existing `snapshot_download`. Nothing else in the architecture changes.
  * Do not hard-code "public, CC BY" in item 35 until the check is done.

### F9. Security: once the Stage 5 simplifications are adopted, a short list of limits is enough - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** Lines 358-365, 730-749, 1088-1107
* **Discrepancy Description:** Critic M-09 asks for a security subsection covering four surfaces. Under the simplifications, most of them shrink or disappear:
  * Session import: still needed.
  * 503-retry flooding: removed by Stage 5 M4.
  * Cancellation keyed on `client_id`: under F6 this is only a skip hint, and a client can affect only its own requests.
  * Client weights: removed by F4.

  Critic N-10 (request-size limits) applies whichever option is chosen.
* **Rationale & Recommendation:**
  * Add three or four lines to §4 or the NFRs:
    * maximum number of labels
    * maximum `aggregate` box area
    * size caps for request bodies and import lists
    * "imports are validated by the existing pydantic models"
  * State `workers=1` as a deploy invariant (Critic N-08). The gate, the caches and the preloaded store are all in-process.
  * Do not write a full threat model.

### F10. Missing external dependency: the Vienna WMTS base map - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** Lines 371-372, 1566-1568; plan L222
* **Discrepancy Description:** Every public visitor streams the base map from the Vienna WMTS. The plan left that service's terms and rate limits unverified, and the design adds no risk entry for it.
* **Rationale & Recommendation:** Add one risk line with the plan's existing fallback ("host a coarse pyramid ourselves", plan L222). Do not build anything new now.

### F11. Stage 5 M5 also makes Critic N-09 (grid origin) moot and shrinks Comprehension #6 - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** Lines 396-410, 956-987
* **Discrepancy Description:**
  * If the `Geometry` model is not added (Stage 5 M5), there is nothing to add an origin to.
  * All planned stores share the `vienna_full*` bbox and zoom, so their grid origins are identical.
  * Comprehension #6 still needs a glossary line, but only for the fields the minimal rule touches.
* **Rationale & Recommendation:**
  * Do not act on N-09.
  * Add one sentence defining the session fields: labels, boxes and hit patches are kept; iterations are cleared.

## Which Stage 6/7 findings the Stage 5 simplifications resolve

| Stage 6/7 finding | Resolved by | Remaining work |
| --- | --- | --- |
| Critic M-03, M-02, M-20 | Stage 5 M2 | none |
| Comprehension #1 | Stage 5 M2 (removes the cost of the contradiction) | reword L265 (F4) |
| Critic M-04, M-07, N-07, M-17 | Stage 5 M1, if Q7 allows | if the swap stays: F2, F3 |
| Critic M-05 | half, by `make_preset.py` L1131-1132 | F5 |
| Critic M-09, N-10 | mostly, by Stage 5 M2 and M4 | F9 |
| Critic N-09 | Stage 5 M5 | none |
| Critic M-06 (fallback ladder) | partly, by the Stage 5 M1 ordering | reuse the plan's z17 / restricted-area fallbacks (plan L219-220, L468) plus a loading page |
| Critic M-01, M-15; Comprehension #2, #3 | none | F7 |
| Critic M-08 | none | F8 |
| CUJ 2 supersede behaviour | not fully | F6 |

## Architecture-level over-build still present (beyond Stage 5)
- `HeatTiles` cache clearing at the swap, and store-versioned query ids (F2).
- `background_blocks = default_blocks` and its three equality tests (F5).
- `should_stop` passed through `scan_store` and `session_service` (F6).
- The e2e pinned-boxes ground truth, and accuracy measured on the Space (F7).

## Architecture-level gaps
- DINOv3 licence check before publishing the Dataset (F8).
- WMTS dependency risk (F10).
- `workers=1` invariant and request-size limits (F9).
- Whether the p95 target applies during `loading` (F3).
