# Consolidated Review Report: `docs/designs/publish_demo.md`

**Mode:** consolidated report, all review rubrics, uninterrupted. No findings were resolved, and the target was not edited.
**Target:** `/workspace/docs/designs/publish_demo.md` (1577 lines). FeatureRange: 1-778. DetailedRange: 779-1577 (starts at `## Detailed Implementation Plan`).
**Goldfish context:** `/workspace/AGENTS.md`, `/workspace/.pi/plans/PLAN_IMPLEMENTATION.md` (linked from the design). Stage 6 read only the document.

## Stage reports

| Stage | Report | Reviewers (all completed, no retries) | 🔴 | 🟡 | 🟢 |
| --- | --- | --- | --- | --- | --- |
| 5 Initial Zoom Out | `zoom_out_report.md` | egm-zoom-out | 0 | 5 | 6 |
| 6 Comprehension | `comprehension_report.md` | egm-comprehension | 0 | 6 | 15 |
| 7 Critic (FeatureRange) | `critic_report.md` | egm-design, egm-structural, egm-style | 1 | 20 | 22 |
| 8 Intermediate Zoom Out | `intermediate_zoom_out_report.md` | egm-zoom-out | 0 | 8 | 3 |
| 9 Implementation Readiness (DetailedRange) | `implementation_readiness_report.md` | egm-implementation-readiness, egm-codebase-details, egm-style | 5 | 29 | 23 |
| **Total raw** | | | **6** | **68** | **69** |

The 143 raw findings collapse into **6 Blocker, 15 Major and 6 Nit action items** below.

**Spot checks by the orchestrator:** two Stage 9 Blockers were checked against the code and hold.
- `src/satfinder/annotations/db.py:70-73` already defines a v4 migration (`iterations.info_json`).
- `.gitignore:5` excludes `data/*`.

The other code claims come from `egm-codebase-details` and were not re-checked here.

## Verdict

**Not ready to implement.** The feature spec can be followed (Stage 6 could paraphrase both halves). The plan has two kinds of problems:

1. **Over-build:** about a third of the architecture defends against load and change cases that have not been measured or do not exist yet. This covers the swap machinery, the client weight cache, cooperative cancellation and session format v2.
2. **Unrunnable steps:** the publish gate, the pool-visibility script, the default-store build path and the phase order cannot be carried out as written.

These two kinds interact. Many Stage 7 and Stage 9 findings are side effects of the over-built parts. **Decide the scope cuts in group A first**, then fix what remains. Fixing every finding line by line would add mitigations to parts that may be removed.

---

## A. Scope decisions to make first (they remove downstream findings)

### 🟡 A1. Measure Q7 (cold start on the real Space) before building the default store and the swap
- **Scope:** §3 L303-346, Q7 L151-154, items 21-25, 30-37, step 7a.3 L1312-1314, phase order L781-799.
- **Problem:** The default store, the background loader, `StoreHolder` swap, `Phase` enum with `degraded`, cache clearing and preset retrain are all built before anyone knows whether a blocking load misses 60 s. The simpler options are a blocking load behind a loading page, or a store baked into the image. Neither is listed as an alternative. The swap also causes its own findings: the loader competes for the 2 cores during cold start, overlays in flight break at the swap, the swap wait is understated, and "usable" is undefined.
- **Action:** Move the Q7 timing trial (blocking `snapshot_download` + preload, current app, private Space) to the start of 7a. Add "loading page" as an alternative and decide on the measured numbers. If the swap stays:
  - do not clear registered heat queries at the swap, since each query holds its own store and scorer (`heat_tiles.py:40-41, 91, 122-128`);
  - measure p95 during `loading`, and lower the loader thread's priority only if the target is missed;
  - fix the `StoreHolder`/Loader API gaps (S9 M7, N10, N11).

### 🟡 A2. Drop the client-side cached weights (Stage 2 `model`) from the publish path
- **Scope:** G4 L100-106, §6 L414-453, Alts I/J/M, items 14, 17, 19, 20, 28, tests 51/53/56.
- **Problem:** The cache saves a 0.2-0.5 s retrain, and the server already caches classifiers per label set (`Variant.clf_cache`, `api.py:117-143`). In return it adds:
  - a trust boundary, because client weights are used whenever forgeable hashes match (Critic M-03);
  - four invalidation keys;
  - `fit_id` and `block_set_id`, which duplicate an existing hash at `compress.py:87`;
  - a return-type change in `train_logistic` with callers the plan does not list;
  - a test that expects behaviour the code does not have.

  The reasoning in G4 also contradicts Alternatives I and M, and Alternative J is labelled rejected but was adopted.
- **Action:** Make Stage 2 a class list over labels only, or move it after publishing. Fix the G4/I/J/M text to match. Reword L265: the freeze comes from the Dataset revision pin plus the existing `fit` provenance check, not from the schema id. This resolves Comprehension #1.

### 🟡 A3. Replace cooperative cancellation and the busy protocol with "skip when superseded"
- **Scope:** §4 L354-365, §7 L479-487, items 18, 20, 21, test 52, 54.
- **Problem:** The design adds `should_stop` through `scan_store` and `session_service`, a 409, per-client tokens, `Busy(position)` with a 503 and `Retry-After`, and viewer retry logic, all for "occasional visitors". This still does not interrupt training, and it does not reach `/api/topk` (`prototypes.py:127-150`). A browser `AbortController` alone is not enough either, because a stale request still holds the one queue slot.
- **Action:** The gate records `latest[client_id]`. When a job reaches the front of the queue, skip it if the same client has a newer seq. A job that is already running finishes. Drop item 18, test 52 and the 409 path. Define the `SearchGate` API for the sync endpoints (S9 M6).

### 🟡 A4. Shrink session format v2 to the rule that is needed now
- **Scope:** §6 L396-412, Alts K/L, items 14-16, 24 (`/api/sessions/check`), 28, tests 50/56; Critic N-09; S9 M10, M25, N5, N6.
- **Problem:** No external sessions exist, and all planned stores share patch size, block size and zoom. The plan still adds:
  - a `Geometry` model that overlaps `api.GEOMETRY`;
  - v1 defaults that conflict with the test world (`tests/app/world.py:53`);
  - a check endpoint;
  - a `check_compatibility` that both returns `refused` and raises;
  - a SQLite migration (see B6).

  The viewer also hard-codes `version: 1` (`static/v2/index.html:554, 559`).
- **Action:** On the existing import path, refuse when `zoom` differs. When `schema_id` differs, clear the iterations and flag "recomputed". Define the session fields in one sentence. Add `Geometry` only when a store with different geometry exists. If v2 is kept anyway, fix B6, M10 and M25.

### 🟡 A5. Use one fixed city-wide background sample for presets and visitor classes
- **Scope:** L308, 315, 334-341, 449-453, items 17, 23, 27, tests 51/57.
- **Problem:** Preset negatives come from the roughly 8 km² default area only (`background_blocks = default_blocks`), yet presets are scored city-wide and in four other areas (Critic M-05). Visitor classes change at the swap, and that change needs an announcement, a `background_id` and equality tests. The swap retrains presets, which then produce the same weights (Stage 5 N2).
- **Action:** At freeze time, pick about 4000 patch vectors once. Spread them across the city, keep them outside all test areas, and store them as a small file next to the default store. Use the sample for both presets and visitor classes. State the existing rule in `make_preset.py` that preset boxes lie inside `default_blocks`.

---

## B. Blockers

### 🔴 B1. Rejected alternatives are attributed to "the author" with no linked record
- **Scope:** L534-726, about 20 entries from A to S2.
- **Problem:** The standard's Alternatives Rule forbids attributing a rejection to a maintainer without a link. Some entries also carry thin reasons (F "out of scope for now"; N "dropped for now"). The reviewers rated this Blocker, Major and Nit; it is kept as Blocker because it breaks a "must" in the standard.
- **Action:** Replace "Rejected by author:" with the concrete trade-off, or link the matching decision in `concepts_brief.md`. Give F a cost figure and move N's Cons text into its rationale.

### 🔴 B2. The phase order does not hold: Phase 6 cannot be tested on its own, and the presets placeholder contradicts itself
- **Scope:** L781-783, 1084-1087, 1117-1124, 1180-1187, 1206-1235, 1261-1262, 1525-1532; S9 M3, M4.
- **Problem:**
  - Item 24 changes `create_app` in Phase 6, but its callers (`app.py`, `serve.py`) and `deploy.yaml presets:` change only in 7a.
  - `pools.json` appears only in 7b.1, while L1121-1124 say both "placeholder until then" and "not before". Test 60 and the Docker `COPY configs/presets/` therefore fail before 7b.1.
  - Phases 5 and 7a both write `deploy.yaml store:`, and nothing orders them.
  - 7a has no default area.
- **Action:** Move items 30-33 into Phase 6, or order 7a before 6. Choose `presets: []` in 7a, or an `lb2024` development preset that 7b.1 replaces. Order the `deploy.yaml` writes, and give 7a a provisional default area.

### 🔴 B3. The default store cannot reach a clean-checkout Docker or Space build, and the store paths disagree
- **Scope:** items 34-39 (L1237-1293), L1550-1552; S9 M5, M8, M16, M29; Comprehension #18.
- **Problem:**
  - `data/` is gitignored (verified), and `space-push` does not upload the store.
  - `make_default_store.py` writes `<out>/<schema_id>/`, but `app.py` opens `<schema_id>__default`.
  - `snapshot_download(local_dir=SATFINDER_DATA_DIR)` lands outside `data_dir()/"features"/<id>`, where every entry point looks (`app.py:28`, `serve.py:51`, `bench.py:37`).
  - The files to copy are not named, and some Make and Docker commands cannot run as written.
- **Action:** Choose how the store enters the build (a `.gitignore` exception, LFS, or a build step) and add it to 7a.3 and the Verification build. Use one directory naming scheme. Download into `features/`. List the files to copy.

### 🔴 B4. The G1 publish gate and the step 5.5 pool gate have no protocol, and the tooling is missing
- **Scope:** G1 L76-91, Q6 L145-150, L275-277, 867-874, 940-945, 1133-1134, 1333-1339; Critic M-01, M-15; Comprehension #2, #3; Stage 8 F7; S9 M15.
- **Problem:**
  - "One click on a pool… 7 of top 10 in 3 of 4 areas" does not define the seeds, the aggregation, the hit definition, or whether results are ranked globally or per area.
  - The showcase check runs in a default area that has no labels.
  - The "preset-style classifier" used in 5.5 does not exist until 7b.1.
  - The bench scripts have no `--eval-config`, no P@10, no one-click mode and no way to choose a store (`bench.py:36-39, 107-112`), and they are not in the file list.
  - It is unclear whether the e2e script or all G1 checks decide publishing.
- **Action:** Split G1 into two gates.
  - **Offline gate (5.5):** median P@10 at least 0.7 over N seeded visible-pool queries, in at least 3 of 4 areas. A hit overlaps a `swimming_pool_visible` object. The classifier case is `bench_classification.py` at 2+2 labels.
  - **Space gate:** timings and the scripted path only.

  Add `bench_retrieval.py`, `bench_classification.py` and `eval/bench.py` as Modify entries. Make the showcase 8/12 check a build-time check in `make_preset.py`. Drop the e2e pinned-boxes fallback. Say where a narrowed criterion is recorded.

### 🔴 B5. `mark_visible_pools.py` is underspecified
- **Scope:** item 3 L821-832, L837-838, 856-863, 937-938; Comprehension #14; Critic N-14.
- **Problem:**
  - There are no numeric hue, saturation or value limits; the brief only says "enough".
  - "Outline pixels" could mean the boundary ring or the whole interior.
  - The output path has no layer, so the `lb2022` and `lb2023` runs overwrite each other.
  - There is no key that matches pools to the builder's polygons (`build_eval_dataset.py:164-178`).
  - The input order relative to `eval-data` is not given, and the CLI is undefined.
- **Action:** Give the numeric limits, define the pixel set, and use the output path `<data>/eval/<layer>/<area>/swimming_pool_visible.geojson` with its own sidecar. Define the matching key and the CLI. Reuse `fetch`, `polygons` and `building_overlap`. State the threshold once in the spec too.

### 🔴 B6. The SQLite migration number is wrong
- **Scope:** item 16 L984-987, test 50 L1430.
- **Problem:** v4 already exists (`db.py:70-73`, verified). The tests assert the current version (`tests/annotations/test_store.py:111, 122, 157, 162, 181`).
- **Action:** If A4 keeps a migration, make it v5 and list the test assertions that must change. If A4 drops the migration, delete item 16's migration and test 50's migration case.

---

## C. Other Majors

### 🟡 C1. DINOv3 licence for the published embeddings is not checked
- **Scope:** L220-221, 292, 742-744, item 35 L1251-1252. (Critic M-08, Stage 8 F8)
- **Action:** Before 7b.2, check whether the DINOv3 terms allow redistributing model outputs. If they are restrictive, use a private Dataset with an `HF_TOKEN` Space secret. Do not hard-code "public, CC BY 4.0" in item 35 until the check is done.

### 🟡 C2. Risks have no mitigations, and security and deploy invariants are missing
- **Scope:** L511-528, 730-749. (Critic M-09, N-08, N-10; Stage 8 F9, F10)
- **Action:**
  - Promote the risks to an H2 "Risks & Mitigations" and give each entry a mitigation, cross-referencing Q6 and Q7.
  - Add short limits: maximum labels, maximum `aggregate` box area, and size caps for request bodies and import lists. Validate imports with the existing pydantic models.
  - State `workers=1` as a deploy invariant.
  - Add a risk entry for the Vienna WMTS dependency, with the plan's fallback (plan L222).

  After A2 and A3, no full threat model is needed.

### 🟡 C3. The p95 < 1.5 s target is not defined under overlapping load or during `loading`
- **Scope:** L67-69, 85-86, 179-185, 348-372, 1566-1568. (Stage 5 M3, Stage 8 F3, Critic M-04, M-16)
- **Problem:** With one worker, the second of two visitors sees about 2 s end to end. That fails the same target Alternative S is rejected on. "Tile requests never wait" cannot be measured.
- **Action:** State whether p95 is end-to-end, and whether it applies to one visitor, to overlapping visitors, and during `loading`. Replace "never wait" with an overlay-tile p95 bound while a search runs.

### 🟡 C4. Undefined terms block a new reader
- **Scope:** "decision A/B" (L303, 334, 400, 441, 452, 526), which clash with Alternatives A/B; "codec", "centre"/"centring", `pca256_int8`; session fields (hit patches, boxes, iterations, params); "variant", "prototype", "selection", "index", `/api/compare`; "global px", `blocks_px`, the dashed area; `/review-core`, `core:` tags, skills. (Critic M-10; Comprehension #4, #5, #6, #15, #16, #20)
- **Action:** Add a short glossary and a Decisions list with links to the brief, or rename the decisions (for example `D-presets`, `D-reanchor`).

### 🟡 C5. Contradictions and untraced figures in the spec
- **Scope and action:**
  - **Refit and schema id:** L265 contradicts L1015 (Comprehension #1; fixed with A2).
  - **basemap.at stamp year:** 2024 at L120 and L663, 2025 at L562 (Critic M-19, Comprehension #11).
  - **Alternative T:** it is "Not rejected", so it is an open G6 question. Move it to Open Questions (Critic M-12).
  - **Alternative J:** it is labelled rejected but was adopted (Critic M-20; fixed with A2).
  - **Water AP figures:** 0.21 and 0.32 at L49-51 and L146 are not in the baseline, and 0.81 is the best area only. Cite the source and give the spread (Critic M-13).
  - **Container claims:** L63-65 say the three claims are "checked", but no check is shown. Cite file and line numbers (Critic M-14, Comprehension #21; `egm-codebase-details` confirmed the missing `--group app`).
  - **"The new `codec:` key, as today":** the key already exists (`configs/deploy.yaml:3`) (S9 N1, Comprehension #19).

### 🟡 C6. G1 sub-criteria cannot be measured
- **Scope:** L86-87, 96, 734. (Critic M-16, M-17, M-18)
- **Action:**
  - Define "usable within 60 s" as "phase `default` reached and the first search answered".
  - Replace "a first screen a non-expert understands without reading" with "a first screen with:" plus the list.
  - For "tile requests never wait", see C3.

### 🟡 C7. Feature-spec structure
- **Scope:** L753 and L765 are H3s under the NFR section. Open questions are numbered Q1, Q2, Q6, Q7. Alternative S2 breaks the lettering. The Stage 1 and Stage 2 headings do not match. Script names and the preset path differ between the diagram and the prose. S2's rejection relies on the Verification Plan. (Critic M-11, N-01 to N-05)
- **Action:** Promote the two H3s to H2, renumber or explain the gaps, align the labels and names, and restate the S2 check inside the spec.

### 🟡 C8. Phase 5 code gaps
- **Scope:** items 1-13. (S9 M1, M2, M12, M13, M14, M26, M28, N2)
- **Problems and actions:**
  - Step 5.1 has no ordered build procedure, and the reliance on the lb2024 eval sets is not stated.
  - The raw store is chosen by file age. Pin it.
  - The eval filter cannot be enforced as written.
  - The new top-level `layer:` key clashes with `CategorySpec.layer` (`datasets.py:193`). Rename it.
  - `default_eval_path` is in the wrong file, and its callers are not listed.
  - `tests/test_smoke.py:31-32` asserts that every `vienna*` region uses `lb2024`. Add it to the Modify list.
  - Fit provenance belongs in `fit_provenance`, and the new key invalidates the existing lb2024 store. Say how that is handled.
  - Placeholder spellings are inconsistent.

### 🟡 C9. App, API and test-plan gaps
- **Scope:** items 20-33, tests 50-62. (S9 M11, M15, M17, M18, M24, M27)
- **Problems and actions:**
  - The result-cache key leaves out the variant, and the response fields are undefined. Under A2/A3, consider dropping the result LRU (Stage 5 N1).
  - The new `create_app` signature leaves the old arguments and several callers unaddressed.
  - The `app.py` override and the startup behaviour are not tested.
  - `make serve` always passes `--region $(REGION)` (`Makefile:23, 55-56`), so the new `deploy.yaml` default is never used.
  - The e2e and concurrency-bench scenarios have gaps.
  - The test plan is missing cases for new logic.

  Re-check this list after group A, because several items disappear.

### 🟡 C10. The core-review manifest is updated too late
- **Scope:** item 48 L1396-1408, L1180-1183, 1570-1571. (S9 M19)
- **Problem:** AGENTS.md requires `/review-core` after core steps. Phase 6 touches core files before item 48 adds them to `.pi/review/core.md`.
- **Action:** Move the manifest update to the start of Phase 6, and make the list match the files that actually change.

---

## D. Nits (grouped)

- **🟢 D1. Wording and precision (spec):**
  - CUJ 2 label count: say "2 Like + 2 Not".
  - Name p50 and p95 in L21.
  - "Shipped" should be "planned to ship".
  - Give a source for the 2.3 s measurement.
  - Subjective or marketing phrases: "most intuitive", "shows off", "a clear message", "costs nothing", "a strong story".
  - Mark unmeasured timings as estimates.
  - Use one term for the queued state.
  - "a "export all"" should be "an".
  - Name the leakage caveat from step 4.1.
  - Give a one-line gloss for each external plan reference.
  - Use one wording for the recruiter path.
  - Name and link FMZK.
  - Explain why `/api/heat/query` trains.

  (Critic N-06, N-11 to N-22; Comprehension #7-#10, #12, #13, #17)
- **🟢 D2. Wording and precision (plan):** "settled by measurement" overstates. The phase-count sentence is unclear. "Not online" is redundant. The help text, notebook output and "measure everything" are not specified. The "about 45 %" share is imprecise. The cleanup items are vague. Fix the grammar at L1557. Explain "the synthetic world". Rename the "recruiter scenario" test. (S9 N13-N23)
- **🟢 D3. Altitude:** implementation constants appear in §3-§7. Keep them in the plan only. (Stage 5 N4)
- **🟢 D4. Small over-build:** the result LRU (Stage 5 N1), the generic eval filter used for one category (N5), and plan housekeeping in the publish scope (N6). Skills cited in items 7, 13 and 40 do not exist in the repo (S9 N3).
- **🟢 D5. Facts the plan can rely on:**
  - Only `huggingface-hub` is a new dependency (S9 N7).
  - The Dockerfile already sets `SATFINDER_DATA_DIR`; the plan's "writable" conflicts with its `/data:ro` header (N8).
  - `huggingface_hub` already passes the import guard (N9).
  - Code to reuse is listed in S9 N12.
- **🟢 D6. Small API notes:** circular import risk between `api.py` and `runtime.py` (S9 N11). Unstated small parameters (S9 N4).

---

## Recommended order of work

1. Decide A1-A5. Each "yes" deletes plan items and findings, as shown in the matrix.
2. Fix the Blockers that remain after step 1: B1, B2, B3, B4, B5, and B6 if a migration survives.
3. C1 (licence) and C2 (risks and limits). These are small and independent.
4. C3-C7 on the spec text, then C8-C10 on the plan.
5. Nits.
6. Re-run Stage 9 on the revised plan. Many C8/C9 findings depend on choices in group A, so the current list will go out of date.

---

## Traceability Matrix

| Action item | Stage 5 (zoom out) | Stage 6 (comprehension) | Stage 7 (critic) | Stage 8 (zoom out) | Stage 9 (readiness) |
| --- | --- | --- | --- | --- | --- |
| A1 Q7 before swap | M1 | — | M-04, M-06, M-07, M-17, N-07 | F1, F2, F3 | M7, N10, N11 |
| A2 Drop client weights | M2, N2, N3 | #1 | M-02, M-03, M-20 | F4 | M9, M20, M21, M22 |
| A3 Skip-when-superseded | M4 | — | M-09 (part) | F6 | M6, M23 |
| A4 Minimal session rule | M5 | #6 | N-09 | F11 | M10, M25, N5, N6 |
| A5 City-wide background | N2 | — | M-05 | F5 | — |
| B1 Alternatives attribution | — | — | B-01 | — | — |
| B2 Phase order / presets | — | — | — | — | B1, M3, M4 |
| B3 Default store in build / paths | — | #18 | — | — | B2, M5, M8, M16, M29 |
| B4 G1 / pool gate protocol | M3 (part) | #2, #3, #9 | M-01, M-15 | F7 | B3, M15 |
| B5 `mark_visible_pools.py` | — | #14 | N-14 | — | B4 |
| B6 Migration v5 | M5 | — | — | — | B5 |
| C1 DINOv3 licence | — | — | M-08 | F8 | — |
| C2 Risks / security / limits | — | — | M-09, N-08, N-10 | F9, F10 | — |
| C3 p95 definition | M3 | — | M-04, M-16 | F3 | M15 (bench part) |
| C4 Undefined terms | — | #4, #5, #6, #15, #16, #20 | M-10 | — | — |
| C5 Contradictions / figures | — | #1, #11, #19, #21 | M-12, M-13, M-14, M-19, M-20 | F4 | N1 |
| C6 Measurable G1 sub-criteria | — | — | M-16, M-17, M-18 | — | — |
| C7 Spec structure | — | #12 | M-11, N-01, N-02, N-03, N-04, N-05 | — | — |
| C8 Phase 5 code gaps | N5 | — | — | — | M1, M2, M12, M13, M14, M26, M28, N2 |
| C9 App / API / tests | N1 | — | — | — | M11, M15, M17, M18, M24, M27 |
| C10 Core-review manifest | — | #20 | — | — | M19 |
| D1 Spec wording | — | #7, #8, #9, #10, #12, #13, #17 | N-06, N-11 to N-22 | — | — |
| D2 Plan wording | — | — | — | — | N13 to N23 |
| D3 Altitude | N4 | — | — | — | — |
| D4 Small over-build | N1, N5, N6 | — | — | — | N3 |
| D5 Facts to rely on | — | — | — | — | N7, N8, N9, N12 |
| D6 Small API notes | — | — | — | — | N4, N11 |
