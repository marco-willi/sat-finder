# Goldfish Review Report

**Target:** `/workspace/docs/designs/publish_demo.md` (`1-1577`)
**Stage:** 5 (Initial Zoom Out)

## Reviewer Status

| Reviewer | Status |
| --- | --- |
| `egm-zoom-out` | completed |

**Severity breakdown:** 0 Blocker, 5 Major, 6 Nit.

The reviewer read the persona, the standard, `/workspace/AGENTS.md`, `/workspace/.pi/plans/PLAN_IMPLEMENTATION.md`, and the full target. It checked the reuse claims against `app.py`, `configs/deploy.yaml`, `src/satfinder/app/api.py`, `src/satfinder/features/store.py`, `src/satfinder/features/compress.py`, `src/satfinder/retrieval/scan.py` and `src/satfinder/annotations/sessions.py`.

**Category results**

| Category | Result |
| --- | --- |
| Context sufficiency | Passes. The overview (L9-37) and problem section (L39-72) say what is built and why. |
| Root problem focus / project alignment | Mostly aligned. The design supersedes Plan Phase 5 and decisions 11/16 explicitly. See M3. |
| YAGNI / premature optimisation | M1, M2, M4, M5, N1, N2 |
| Reinventing the wheel | N3. The other reuse claims were verified: `sample_patches(blocks=...)`, `check_region_layer`, `scan_store`, `bench_discover.py`, `e2e_ui.py`, fit-provenance refusal. |
| Altitude drops | N4, N5 |
| Architectural dead-ends | None found. |

## Prioritized Findings (Blockers -> Major -> Nits)

No Blockers were reported.

### M1. Default-store / background-download / swap machinery is built before Q7 is measured - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** L44-49, L151-154 (Q7), §3 L303-346, items 21-25 and 30-37, phase ordering L781-799, Step 7a.3 L1312-1314
* **Discrepancy Description**: The design says the 60 s / 5 min cold-start targets rest on numbers nobody has measured (disk, Dataset download speed, wake-up time). It still builds the full two-store architecture before measuring them: the default store, `make_default_store.py`, a `Loader` thread, a `Phase` enum with `degraded`, a `StoreHolder` swap under the gate, cache clearing, preset retraining at the swap, and "all of Vienna loaded" messaging. The Q7 trial comes later, in 7a.3. The Alternatives section never weighs the simplest option ("block until loaded, show a progress page"). It also never considers baking the full store into the image.
* **Rationale & Recommendation**: This is the most expensive part of the online design, and Q7 alone decides whether it is needed. Move the Q7 trial to the very start of 7a: run the current app with a blocking `snapshot_download` + preload on a private Space. Add the default-store + swap path only if the measured cold start misses 60 s. Add "loading page" as an explicit alternative and accept or reject it on the measured numbers.

### M2. Stage 2 (several classes with cached weights) is a publish blocker but not needed for the recruiter path - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** G4 L100-106; §6 Stage 2 L414-453; Alt M L647-654; items 14, 17, 19, 20, 28; tests 51, 53
* **Discrepancy Description**: Alt M says "a one-minute visit uses one class at most", yet G4 makes both stages required before publishing. Stage 2 adds a browser-side base64 float32 weight cache, four invalidation keys (`fit_id`, `schema_id`, `background_id`, `labels_hash`), a new hash fingerprint, a cache-equals-retrain test and a class-list UI. All of this saves classifier training that takes 0.2-0.5 s. The server already caches trained classifiers per label set (`Variant.clf_cache`, api.py:117-143). Future Improvements (L767-769) names Graz transfer as the real motivation, and Graz is a Non-Goal.
* **Rationale & Recommendation**: This is a speculative layer on the publish path, and it brings a stale-cache risk. Make Stage 1 the publish requirement. Ship Stage 2 later without the `model` cache, since retraining from labels on load costs under 1 s.

### M3. Serialising searches does not by itself meet "p95 < 1.5 s" with two visitors - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** Problem L67-69; G1 L85; CUJ 3 L179-185; §4 L348-372; Alt S L700-706; Verification L1566-1568
* **Discrepancy Description**: The root problem is two concurrent searches each taking about 2.3 s. The fix is one search worker with a queue of 1. Under that fix the second visitor waits about 1 s and then runs for about 1 s, so their end-to-end latency is about 2 s. That fails the same 1.5 s p95 that Alt S is rejected on. The Verification Plan (`--concurrency 2`) does not say whether queue wait counts toward p95.
* **Rationale & Recommendation**: The gate could pass by measuring only in-worker time while users still see the contention. Define the metric: is p95 end-to-end, and does it apply to single-visitor or overlapping load? Either make 1.5 s a single-visitor target with a separate bound for overlap, or show by measurement that serialisation brings end-to-end p95 under 1.5 s.

### M4. Server-side cancellation, bounded queue and 503 busy protocol for "occasional visitors" - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** §4 L354-365; §7 L479-487; item 21 `SearchGate` L1032-1045; item 18 `should_stop` in `scan_store`; tests 52, 54
* **Discrepancy Description**: The design adds a per-tab `client_id` + `seq`, cooperative cancellation through `scan_store` and `session_service`, `Busy(position)`, 503 with `Retry-After`, 409 for cancelled requests, and viewer retry logic. Alt F (L582) expects "occasional visitors". Most of the need for cancellation comes from auto-search on every label, which a 300 ms debounce already limits. Cancellation saves at most about 1 s, and it cannot interrupt training (L520-522).
* **Rationale & Recommendation**: This is a lot of protocol and state for a rare, unmeasured load case. Start with a single-thread executor or lock plus the debounce. Use browser `AbortController` and ignore stale responses. Add server-side cancellation and the busy protocol only if the Space concurrency benchmark shows they are needed.

### M5. Session format v2, geometry field, re-anchoring endpoint and SQLite migration before any external sessions exist - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** CUJ 4 L187-197; §6 L396-412; Alts K/L L629-645; items 14-16, 24 (`/api/sessions/check`); tests 50, 56
* **Discrepancy Description**: The Space has never been public (Plan decision 10), so only the author has `lb2024` sessions. The design still adds `SCHEMA_VERSION = 2` with a `Geometry` model, v1-to-v2 import defaults, a refuse/reanchor/ok rule, a new endpoint and SQLite migration v4. `Session` already stores `zoom` (sessions.py:63-65), and patch and block size are the same across every planned store.
* **Rationale & Recommendation**: Most of this guards against changes that affect only the author, or against rebuilds the freeze rule (L262-267) is meant to prevent. Keep a minimal rule on the existing import path: refuse on `zoom` mismatch, and on `schema_id` mismatch clear iterations and flag "recomputed". Do this with no format bump and no migration. Add `Geometry` when a store with a different patch or block size actually exists.

### N1. A third cache (result LRU) without a measured need - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** §4 L366-368; item 24 L1097-1099; test 56
* **Discrepancy Description**: A 32-entry discovery-result LRU is added on top of `clf_cache` and the `HeatTiles` LRU. All three must be keyed by the holder version and cleared at the swap. The benefit is saving a round that takes about 1 s.
* **Rationale & Recommendation**: Drop it until a measurement shows that repeated identical requests matter.

### N2. Retraining presets after the swap is redundant - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** §3 L315; item 22 L1060; tests 51, 57
* **Discrepancy Description**: Presets sample their background only from `default_blocks`, and the tests assert identical weights on the subset store and the full store. Retraining after the swap therefore produces the same model.
* **Rationale & Recommendation**: Keep the preset models across the swap and rely on the equality test.

### N3. The `block_set_id` helper duplicates the existing fit-block hash - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** item 19 L1012-1017; `background_id` L429
* **Discrepancy Description**: `src/satfinder/features/compress.py:87` already computes `sha1(json.dumps(sorted(blocks)))[:12]` inline in `fit_provenance`. `codec.json["fit"]` already records the fit provenance, which covers part of what the proposed `fit_id` content hash is for.
* **Rationale & Recommendation**: If M2 is kept, pull the existing hash into one shared helper rather than adding a parallel one. Say why `codec.json["fit"]` is not enough before adding a content-based `fit_id`.

### N4. Altitude drops in the architecture sections - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** §3 L311-312 (5/20/60 s backoff); §4 L358-365 (status codes and body shape); §6 L423-433 (`model` struct hash details); §7 L475-478 (`matchMedia`); §7 L480 (300 ms debounce)
* **Discrepancy Description**: Implementation constants appear in the architecture narrative, and the Detailed Implementation Plan repeats them.
* **Rationale & Recommendation**: Keep them only in the Detailed Implementation Plan. In §3-§7, describe components, data flow and invariants.

### N5. Generic eval filter mechanism for a single use - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** item 4 L834-843 (`filter_file` + `filter_property` in `EvalConfig`)
* **Discrepancy Description**: A general property-filter mechanism is added for one category (`swimming_pool_visible`).
* **Rationale & Recommendation**: It is small enough to keep. A simpler path is to point the category at the visibility geojson as its label source. Do not extend the mechanism further without a second use.

### N6. Plan housekeeping in the publish scope - Severity: Nit
* **Reviewer Lens:** `egm-zoom-out`
* **Affected Scope:** items 46 (L1381-1389) and 47
* **Discrepancy Description**: Sorting the decision table, fixing the status line and moving about 165 lines of history have nothing to do with publishing the demo.
* **Rationale & Recommendation**: Keep only "replace Phase 5 with Phases 5-8" and the superseded/dropped decision markers. Do the rest of the cleanup as a separate chore.
