# Goldfish Review Report: Stage 9 (Implementation Readiness Test)

**Target:** `/workspace/docs/designs/publish_demo.md` (DetailedRange: `## Detailed Implementation Plan` to the end of the file, lines 779-1577)

**GoldfishContext:** `/workspace/AGENTS.md`, `/workspace/.pi/plans/PLAN_IMPLEMENTATION.md`

## Reviewer Status

| Reviewer | Status | Raw findings |
| --- | --- | --- |
| `egm-implementation-readiness` | completed | 4 Blockers, 15 Majors, 4 Nits |
| `egm-codebase-details` | completed | 2 Blockers, 21 Majors, 12 Nits (plus one reuse list) |
| `egm-style` | completed | 0 Blockers, 8 Majors, 13 Nits |

No reviewer had to be retried.

**After deduplication:** 5 Blockers, 29 Majors and 23 Nits (57 findings). Under each finding, "Sources" lists the raw finding ids from the reviewers. When reviewers gave the same issue different severities, this report uses the highest one, except where a finding says otherwise.

**Overall verdict:** NOT READY. Two of the three reviewers gave this verdict explicitly. The Blockers have to be fixed before someone new to the code can implement the plan without guessing.

Note: `egm-implementation-readiness` did not check its claims against the code. `egm-codebase-details` did, and confirmed several plan claims: `--group app` is missing from `pyproject.toml`; `check_region_layer`, `open_store`, `tile_root`, `sample_patches(k, rng, blocks)` and the `SATFINDER_FEATURES`/`SATFINDER_REGION` variables exist; and `FeatureSchema.imagery_layer` is part of the schema id.

---

## Prioritized Findings (Blockers -> Major -> Nits)

### 🔴 B1. Phase 6 does not end in a buildable, testable state; the presets placeholder contradicts itself - Severity: Blocker
* **Reviewer Lens:** `egm-implementation-readiness`, `egm-style`, `egm-codebase-details`
* **Sources:** implementation-readiness-1-1, style-1-5, codebase-details-1-20 (presets part)
* **Affected Scope:** Lines 781-783, 1084-1087, 1117-1124, 1180-1183, 1187, 1206-1235, 1261-1262, 1525-1532
* **Discrepancy Description:**
  * Item 24 (Phase 6) changes the signature of `create_app`. Its callers, `app.py` (item 32) and `scripts/serve.py` (item 33), are only updated in Phase 7a.
  * `PresetRegistry` reads its names from `deploy.yaml` `presets:`, which is only added in 7a.
  * `configs/presets/pools.json` is only created in 7b.1, and lines 1121-1124 say both "Placeholder until then" and "not before".
  * Despite this, the Phase 6 outcome requires `e2e_ui.py` to pass, and test 60 checks that every preset file exists.
  * The Dockerfile's `COPY configs/presets/` in 7a.3 fails, because the folder does not exist yet.
  * Taken together, this contradicts the claim that Phases 5, 6 and 7a can run in parallel.
* **Rationale & Recommendation:**
  * Either move items 30-33 into Phase 6 or put 7a before 6.
  * Choose one of two options and state it: "`presets: []`, no file, in 7a", or a development or placeholder preset on `lb2024` that 7b.1 replaces.
  * Say what test 60, the Phase 6 e2e scenario and the Docker `COPY` do before 7b.1.

### 🔴 B2. A clean-checkout Docker build or Space build cannot contain `data/default/` - Severity: Blocker
* **Reviewer Lens:** `egm-implementation-readiness`, `egm-codebase-details`
* **Sources:** implementation-readiness-1-2, codebase-details-1-20 (default-store part)
* **Affected Scope:** Lines 1261-1272, 1312, 1550-1552
* **Discrepancy Description:**
  * `data/` is gitignored, yet item 36 copies `data/default/` into the image and step 7a.3 and the Verification Plan both require "a clean checkout".
  * Nothing says how the default store (about 50 MB) gets into the build context: a `.gitignore` exception, LFS, or `make default-store` run first.
  * `space-push` (item 39) does not upload the store.
  * Step 7a.3 never runs `make default-store`.
* **Rationale & Recommendation:**
  * Choose how the store gets into the build.
  * Add `.gitignore` and `.gitattributes` to the file list if they change.
  * List the store among the files `space-push` uploads.
  * Make the store build an explicit prerequisite in 7a.3 and in the Verification build step.

### 🔴 B3. The pool gate (step 5.5) and the pilot comparison cannot be run: metrics undefined, benchmark tooling missing - Severity: Blocker
* **Reviewer Lens:** `egm-implementation-readiness`, `egm-codebase-details`, `egm-style`
* **Sources:** implementation-readiness-1-3, codebase-details-1-2, style-1-4
* **Affected Scope:** Lines 867-874, 940-945
* **Discrepancy Description:**
  * **"One-click P@10" is undefined:**
    * which pools are the seeds, and how many;
    * point query or box query;
    * whether "≥ 7 of 10" applies to the mean, the median, or the share of queries that pass.
  * **"Preset-style classifier P@10" is undefined:** no number of labels, no background, no seed. Item 7 uses "AP at n = 20", which is a different quantity.
  * **The benchmark scripts lack what the plan uses:**
    * `scripts/bench_retrieval.py` (lines 41-46) and `scripts/bench_classification.py` (lines 49-61) have no `--eval-config` flag;
    * neither reports P@10, only P@100 (`bench_retrieval.py:79`, `bench_classification.py:84-86`);
    * `bench_retrieval` has no one-click mode (`--n-objects 3`);
    * neither script can choose a store: `make_harness` always uses the newest raw store and compresses all 13 `DEFAULT_VARIANTS` (`src/satfinder/eval/bench.py:36-39,107-112`).
  * Neither script, nor `eval/bench.py`, is in the file list.
  * The failure branches do not say which file or field gets edited.
* **Rationale & Recommendation:**
  * Add `scripts/bench_retrieval.py`, `scripts/bench_classification.py` and `src/satfinder/eval/bench.py` as Modify entries, with these flags: eval config/layer path, source store, variants, a P@10 metric and `--n-objects 1`.
  * Write down the query protocol and the classifier protocol (number of labels, background blocks, seed, aggregation rule).
  * Say where a narrowed criterion gets recorded.

### 🔴 B4. `mark_visible_pools.py` leaves its thresholds, inputs, matching key and output path open - Severity: Blocker
* **Reviewer Lens:** `egm-implementation-readiness`, `egm-codebase-details`, `egm-style`
* **Sources:** implementation-readiness-1-4, codebase-details-1-7, style-1-1
* **Affected Scope:** Lines 821-832, 837-838, 856-863, 937-938
* **Discrepancy Description:**
  * **Thresholds:** "Saturation and value above the brief's limits" gives no numbers. The brief (`concepts_brief.md:70`) only says "enough saturation and brightness".
  * **Pixel set:** "Share of outline pixels" is ambiguous: the boundary ring, or the whole interior?
  * **Output path:** the script writes `<data>/eval/<area>/` with no layer in the path. Item 6 moves eval sets to `<data>/eval/<layer>/<area>/`, so the `lb2022` and `lb2023` runs overwrite each other, and `filter_file` resolves to a different folder.
  * **Matching key:** builder features carry only `{"category": cat}` (`scripts/build_eval_dataset.py:164-178`), so pools cannot be matched to builder polygons.
  * **Order:** in step 5.4 the script runs before `eval-data`, so it would have to read the raw WFS cache (`<data>/eval/raw/<area>/FMZKGEWOGD.geojson`) and drop indoor pools again.
  * **Undefined:** the CLI, and which `meta.json` the script writes to.
* **Rationale & Recommendation:**
  * Give the hue, saturation and value limits as numbers.
  * Define the pixel set.
  * Fix the input file and the output path `<data>/eval/<layer>/<area>/swimming_pool_visible.geojson`, plus its own metadata sidecar.
  * Define the matching key (FMZK object id or geometry hash) and the CLI.
  * Reuse `fetch`, `polygons` and `building_overlap`.

### 🔴 B5. The SQLite migration number is wrong (v4 already exists) - Severity: Blocker
* **Reviewer Lens:** `egm-codebase-details`
* **Sources:** codebase-details-1-1
* **Affected Scope:** Lines 984-987, 1430 (test 50)
* **Discrepancy Description:** The plan calls this "Migration to `user_version` 4", and test 50 says "v3 to v4". But `src/satfinder/annotations/db.py:70-73` already has a v4 migration (`iterations.info_json`), and `tests/annotations/test_store.py:111,122,181` (plus `:157,162`) assert the current versions.
* **Rationale & Recommendation:** Change it to migration v5 (from v4), and list the existing assertions in `test_store.py` that must change.

---

### 🟡 M1. Step 5.1 has no ordered build procedure, and Phase 5 relies on the lb2024 eval sets without saying so - Severity: Major
* **Sources:** implementation-readiness-1-5, codebase-details-1-22
* **Affected Scope:** Lines 806-886, 904-910, 923-928, 937-938
* **Discrepancy Description:**
  * The order tiles (`pilot-years`) → `pool-visibility` → `eval-data` is only implied.
  * `pilot-years` names no regions, no `--exclude-eval` value and no output location.
  * `vienna_lb2022.yaml` lists four areas, but only the pilot is extracted at this point.
  * Step 5.2 fits with `--exclude-eval all --eval-config vienna`, which reads the lb2024 eval sets, before 5.4 builds the new-layer sets. This works only because the test areas are defined by bounding box.
* **Rationale & Recommendation:**
  * List the commands in order.
  * Say whether `eval-data` is limited to `AREAS=pilot`.
  * Either state the lb2024-exclusion dependency or reorder the steps.

### 🟡 M2. Which raw store is used depends on file age, and the plan never pins it - Severity: Major
* **Sources:** codebase-details-1-3
* **Affected Scope:** Lines 856-863, 904-917, 923-928
* **Discrepancy Description:**
  * With the lb2022, lb2023 and lb2024 stores side by side, every default picks "the newest": `bench.raw_store_dir()` (`bench.py:36-39`), `compress_store.py:41` (with different logic), `fit_center.py:34` and `build_eval_dataset.py:230`.
  * `build-vienna`, `pilot-years` and `eval-data` pass no `--source`.
* **Rationale & Recommendation:** Require `--source <schema_id>`, or a lookup by layer, everywhere.

### 🟡 M3. Phases 5 and 7a both write `deploy.yaml` `store:`, and nothing orders them - Severity: Major
* **Sources:** implementation-readiness-1-6
* **Affected Scope:** Lines 933-935, 1206-1211, 1312-1314
* **Discrepancy Description:** 7a points `store`/`default_store` at lb2024, and 5.3 overwrites `store` with the summer store. If 5.3 lands during 7a, the default-store schema check fails.
* **Rationale & Recommendation:** Assign each key to one phase. For example, 5.3 only records the freeze, and `deploy.yaml` is switched in 7b.1.

### 🟡 M4. Phase 7a has no default area, and the default-area rule cannot be checked - Severity: Major
* **Sources:** implementation-readiness-1-7, style-1-9
* **Affected Scope:** Lines 1209-1211, 1312-1314, 1318-1321, 1366-1367
* **Discrepancy Description:**
  * The 7a trial needs `default_blocks`, but Q2 is only decided in 7b.1.
  * The 7a.3 command sequence is missing: `default-store` → `publish-store` → pin the revision → `space-push` to a private Space.
  * The Space id (`marco-willi/sat-finder-v2`) and the private/public switch are missing.
  * The selection rule ("inner-city blocks with visible pools... at the showcase box") and the README phrase "how well it shows off" are subjective.
* **Rationale & Recommendation:**
  * Pin a trial block list.
  * List the 7a.3 commands.
  * Add the Space id and say how visibility is switched.
  * Make the selection rule measurable, for example "≥ 8 of 12 correct cards" and a size limit.

### 🟡 M5. Default-store directory names disagree - Severity: Major
* **Sources:** implementation-readiness-1-8, style-1-8
* **Affected Scope:** Lines 1219-1221, 1241-1246 (and §2 line 289 for context)
* **Discrepancy Description:** `make_default_store.py` writes `<out>/<schema_id>/`, while `app.py` opens `/app/default/<default_store>` = `<schema_id>__default`. As written, the app would not find the store.
* **Rationale & Recommendation:** Use one name, and say whether `open_store` accepts a directory name that differs from the schema id.

### 🟡 M6. `SearchGate` semantics are incomplete and do not fit the sync endpoints - Severity: Major
* **Sources:** implementation-readiness-1-9, codebase-details-1-14, style-1-14 (token part)
* **Affected Scope:** Lines 1032-1045, 1038-1040, 1091, 1459-1468
* **Discrepancy Description:**
  * When a client sends a newer seq while its older request is waiting, the gate returns `Busy`. CUJ 3 requires the waiting request to be replaced.
  * Not specified:
    * what a cancelled waiting job does;
    * the meaning of `position`;
    * behaviour when `client_id = None`;
    * when `latest[...]` entries are cleaned up;
    * whether `exclusive()` is sync or async, and what new requests do while it is held.
  * The "older token" is never introduced.
  * `run` is `async`, but every `api.py` endpoint is a plain `def` that runs in the threadpool.
  * The interaction between debounce, `seq` and the result cache is not stated.
* **Rationale & Recommendation:**
  * Spell out each rule.
  * Introduce the cancellation token.
  * State that the gated endpoints become `async def` and `await gate.run(...)`.

### 🟡 M7. The `StoreHolder` and Loader API are inconsistent and missing pieces - Severity: Major
* **Sources:** implementation-readiness-1-10
* **Affected Scope:** Lines 1047-1064, 1084-1087, 1100-1101
* **Discrepancy Description:**
  * `current()` returns one `Variant`, but the local path holds several variants. No lookup by name is given, and the meaning of `version` is not given.
  * `download_progress` has no measuring method (`snapshot_download` has no progress callback).
  * The "classifier cache" that the swap clears is not located.
  * When `phase = loading` is set is not stated.
* **Rationale & Recommendation:** Define each of these.

### 🟡 M8. The download location does not match where the app looks for stores - Severity: Major
* **Sources:** codebase-details-1-21
* **Affected Scope:** Lines 1056-1058, 1251-1254
* **Discrepancy Description:** `snapshot_download(..., local_dir=SATFINDER_DATA_DIR)` puts files at `/data/<schema_id>/`. Every entry point resolves stores at `data_dir()/"features"/<id>` (`app.py:28`, `serve.py:51`, `bench.py:37`).
* **Rationale & Recommendation:** State the exact path the loader opens, or upload under `features/<schema_id>/`.

### 🟡 M9. Model cache keys and the model format are underspecified, and the keys leave out classifier settings - Severity: Major
* **Sources:** implementation-readiness-1-11, codebase-details-1-10, codebase-details-1-27, style-1-14 (serialisation part)
* **Affected Scope:** Lines 979, 998-1000, 1012-1017, 1023-1026, 1453-1456
* **Discrepancy Description:**
  * Not specified:
    * how `labels_hash`, `block_set_id` and `fit_id` are serialised and hashed;
    * which `SessionParams` fields count;
    * the arguments of `to_model(...)`;
    * the vector space of `w`, and how centring is folded in when vectors are normalised;
    * the default of `background_id`.
  * The model-cache match leaves out `lr_lam`, `lr_background`, `lr_neg_share` and `seed` (`models.py:62-66`). The current key in `api.py:134-137` includes them, so changing a setting in "Advanced" would silently reuse a stale model.
  * `labels_hash(session)` does not match `train_logistic`, which receives annotations.
* **Rationale & Recommendation:**
  * Specify each of these. Test 51 depends on them.
  * Use the same encoding as `fit_provenance` (`compress.py:80-87`).
  * Add the classifier settings to the cache key.

### 🟡 M10. `check_compatibility` both returns `refused` and raises, and preset geometry checks have no store - Severity: Major
* **Sources:** implementation-readiness-1-12
* **Affected Scope:** Lines 972-978, 1106-1107, 1503-1504
* **Discrepancy Description:**
  * `refused` is listed as a return status, but the same branch raises `SessionMismatchError`. Where that error is defined is not stated.
  * How the served store's `Geometry` (`block_tiles`) is derived is not stated.
  * `PresetRegistry.load(dir, names)` has no store argument, yet test 57 expects a geometry refusal "at load".
  * Whether a refused preset aborts startup or is skipped is not stated.
* **Rationale & Recommendation:** Pick one behaviour (return or raise), add the store argument, and define the startup behaviour.

### 🟡 M11. Result-cache key and API response fields are undefined; the key leaves out the variant - Severity: Major
* **Sources:** implementation-readiness-1-13, codebase-details-1-15, style-1-14 (index part)
* **Affected Scope:** Lines 1095-1099, 1105, 1166-1168
* **Discrepancy Description:**
  * "index" in the key is ambiguous.
  * Which endpoints use the cache is not stated.
  * The fields behind "N similar spots, T s" are undefined.
  * The gated part of `/api/heat/query` is not split out.
  * `DiscoverRequest.variant` (`api.py:84`) is missing from the key.
* **Rationale & Recommendation:** Define the key (variant included) and the response fields.

### 🟡 M12. The eval filter cannot be enforced as written - Severity: Major
* **Sources:** implementation-readiness-1-14, codebase-details-1-5, codebase-details-1-8
* **Affected Scope:** Lines 834-854, 1522
* **Discrepancy Description:**
  * Item 4 leaves out the top-level layer field that item 5 adds.
  * `EvalSet.validate()` takes no arguments and runs from `.npz` (`datasets.py:243,301-320`), with no config or filter path.
  * It is not stated how `-1` interacts with the coverage rule that negatives cover at most 5 % (neg ≤ 0.05).
  * The base directory of `filter_file` is unclear.
  * Hidden pools stay in `objects` (`build_eval_dataset.py:162`), so they still count in `split_objects` and in object recall.
* **Rationale & Recommendation:**
  * Move the layer check into `build_area`, or add the needed fields to `EvalSet`.
  * Drop filtered features from `objects`.
  * Define the base directory and the `-1` rules.

### 🟡 M13. The new top-level `layer:` key clashes with the existing `CategorySpec.layer` - Severity: Major
* **Sources:** codebase-details-1-4
* **Affected Scope:** Lines 842-843, 849, 860
* **Discrepancy Description:** `layer` already means the FMZK WFS layer (`datasets.py:193`, `configs/eval/vienna.yaml`, and the per-category `meta.json` at `build_eval_dataset.py:180`).
* **Rationale & Recommendation:** Name the new key `imagery_layer`, matching `FeatureSchema`.

### 🟡 M14. The plan puts `default_eval_path` in the wrong file and does not list its callers - Severity: Major
* **Sources:** codebase-details-1-6
* **Affected Scope:** Lines 861-863
* **Discrepancy Description:**
  * The function is defined at `datasets.py:323`, not in `build_eval_dataset.py`.
  * `build_area` hard-codes its path (`:137`).
  * Its callers are `eval/bench.py:108`, `fit_center.py:43`, `compress_store.py:45`, `positional_basis.py:37` and `bench_system.py:174`.
* **Rationale & Recommendation:** Fix the location, and say which callers pass the layer and how they get it.

### 🟡 M15. Gaps in the recruiter e2e scenario and the concurrency bench - Severity: Major
* **Sources:** implementation-readiness-1-15, style-1-6, style-1-7
* **Affected Scope:** Lines 1333-1340, 1345-1348, 1566-1568
* **Discrepancy Description:**
  * The click and label steps have no fixed coordinates and no rule for choosing cards.
  * "A pinned list of expected boxes in the preset file" is not a field of item 23 and is not written by `make_preset.py`.
  * The gate compares against the idle tile p95, but item 43 does not measure it.
  * The bench workload (labels and queries) is not specified.
* **Rationale & Recommendation:**
  * Add an `expected` field to items 23 and 27.
  * Add an idle pass to `bench_discover.py`.
  * Fix the coordinates and the workload.

### 🟡 M16. Docker and Make commands cannot run as written - Severity: Major
* **Sources:** implementation-readiness-1-16, style-1-2, codebase-details-1-20 (COPY part)
* **Affected Scope:** Lines 1261-1262, 1290-1293, 1332, 1563
* **Discrepancy Description:**
  * `COPY configs/deploy.yaml configs/presets/ configs/regions/` has no destination, and a multi-source copy of directories merges their contents into one folder.
  * In `make e2e-space URL=<space> --cold`, make treats `--cold` as its own option.
  * The `space-push` file list is not stated.
* **Rationale & Recommendation:** Give separate `COPY src dest` lines, add a `COLD=1` variable, and list the uploaded files.

### 🟡 M17. `app.py` override and startup behaviour are open and untested - Severity: Major
* **Sources:** implementation-readiness-1-17
* **Affected Scope:** Lines 1213-1227
* **Discrepancy Description:**
  * With `SATFINDER_FEATURES` set, it is not stated whether the default store, the schema check and the Loader are skipped.
  * There is no test for a missing `deploy.yaml`, and none for the schema check.
* **Rationale & Recommendation:** Specify the behaviour and add `tests/app/test_app_startup.py`, or a similar file.

### 🟡 M18. The test plan is missing cases for new logic - Severity: Major
* **Sources:** implementation-readiness-1-18
* **Affected Scope:** Lines 1420-1546
* **Discrepancy Description:**
  * No tests for:
    * `mark_visible_pools.py`;
    * `make_preset.py` validations;
    * exclusion provenance across several areas, and the refusal to reuse a fit;
    * `heat_tiles.clear()` and the version in query ids;
    * `labels_hash` determinism;
    * replacing the waiting job in the gate;
    * `publish_store.py` refusing raw stores.
  * Test 58 asserts behaviour (refusing an empty block list) that item 34 does not specify.
* **Rationale & Recommendation:** Add these tests, and specify the behaviour test 58 asserts.

### 🟡 M19. The core-review manifest is updated too late and is stale - Severity: Major
* **Sources:** implementation-readiness-1-19, codebase-details-1-31
* **Affected Scope:** Lines 1180-1183, 1396-1408, 1570-1571
* **Discrepancy Description:**
  * Item 48 (Phase 8) adds the runtime, gate, preset, cache and filter rows, but `/review-core 5` and `/review-core 6` run earlier.
  * The Phase 6 review list leaves out `search_gate.py`, `runtime.py` and `presets.py`.
  * `.pi/review/core.md:21` already lists `eval/datasets.py`, and its "Persistence" row (line 17) still says "v1→v3".
* **Rationale & Recommendation:** Split item 48 across Phases 5 and 6, and update the stale rows.

### 🟡 M20. Changing what `train_logistic` returns breaks callers the plan does not list - Severity: Major
* **Sources:** codebase-details-1-9
* **Affected Scope:** Lines 1023-1028
* **Discrepancy Description:**
  * `train_logistic` currently returns a `LogisticRetriever` (`session_service.py:79-92`).
  * `Variant.classifier` and `clf_cache` (`api.py:132-143`), `heat_query` (`api.py:304`) and `/api/heatmap` (`api.py:247`) use it as a scorer.
  * `tests/app/test_api_discover.py:193-194` monkeypatches it.
* **Rationale & Recommendation:** List these callers, and decide whether `clf_cache` is replaced or kept.

### 🟡 M21. Test 53 expects behaviour the code does not have - Severity: Major
* **Sources:** codebase-details-1-11
* **Affected Scope:** Line 1455
* **Discrepancy Description:** The test expects `train_ms` to be absent on a cache hit, but `discover` always sets `info["train_ms"]` (`session_service.py:133`).
* **Rationale & Recommendation:** Specify the change to `discover`, or fix the test.

### 🟡 M22. Results have no field for the model used - Severity: Major
* **Sources:** codebase-details-1-12
* **Affected Scope:** Lines 1027-1028, 1095-1096
* **Discrepancy Description:** `DiscoveryResult` (`session_service.py:40-44`) has no model field, and `compare` runs `discover` twice (`:202-219`).
* **Rationale & Recommendation:** Define the field and the shape of the `compare` response.

### 🟡 M23. Cancellation does not reach `/api/topk` - Severity: Major
* **Sources:** codebase-details-1-13
* **Affected Scope:** Lines 1005-1007, 1091
* **Discrepancy Description:** Only `scan_store` gets `should_stop`. `PrototypeRetriever.search_all` (`prototypes.py:133-150`) and the `scan` wrappers (`prototypes.py:127-131`, `linear.py:217-218`) do not pass it on.
* **Rationale & Recommendation:** Add `should_stop` to these functions, or remove topk from the gate.

### 🟡 M24. The new `create_app` signature leaves the old arguments and several callers unaddressed - Severity: Major
* **Sources:** codebase-details-1-16
* **Affected Scope:** Lines 1084-1087
* **Discrepancy Description:**
  * It is not stated whether `wmts_template`, `attribution`, `static_dir` and `sessions` stay (`api.py:162-169`).
  * Callers not listed: `scripts/bench_discover.py:62`, `tests/app/test_heat_tiles.py:22`, `tests/app/test_api_discover.py:17,128,280` and `tests/app/test_api.py:35`.
* **Rationale & Recommendation:** State the full new signature and list every caller.

### 🟡 M25. The viewer hard-codes session format v1 - Severity: Major
* **Sources:** codebase-details-1-17
* **Affected Scope:** Lines 1139-1178
* **Discrepancy Description:** `static/v2/index.html` exports `version: 1` (line 554), rejects versions above 1 (line 559), and `newSession()` (line 263) leaves out `geometry`/`model`.
* **Rationale & Recommendation:** Add the version bump and the new fields to item 28.

### 🟡 M26. An existing smoke test fails once the new region files are added - Severity: Major
* **Sources:** codebase-details-1-18
* **Affected Scope:** Lines 808-819, 890-894, 1542-1546
* **Discrepancy Description:** `tests/test_smoke.py:31-32` asserts that every `vienna*` region uses `lb2024`.
* **Rationale & Recommendation:** Item 62 must replace that assertion, not just add a new one.

### 🟡 M27. `make serve` overrides the new region default - Severity: Major
* **Sources:** codebase-details-1-19
* **Affected Scope:** Lines 1229-1235, 1560
* **Discrepancy Description:** `serve` always passes `--region $(REGION)` (`Makefile:23,55-56`), so the default from `deploy.yaml` is never used and `check_region_layer` fails on the summer store.
* **Rationale & Recommendation:** Add the Makefile `serve` target to item 13 or item 39.

### 🟡 M28. Fit provenance belongs in `fit_provenance`, and the new key invalidates the existing lb2024 store - Severity: Major
* **Sources:** codebase-details-1-23
* **Affected Scope:** Lines 908-917
* **Discrepancy Description:**
  * Both scripts get their provenance from `compress.py:75-88`, so the excluded areas belong there, not in two separate scripts.
  * Because of the refuse check at `compress.py:127`, a new provenance key makes the lb2024 deploy store count as fitted with different settings, so re-running `build-vienna` on lb2024 refuses.
* **Rationale & Recommendation:** Extend `fit_provenance` in one place, state the impact on the lb2024 store, and give the refit step.

### 🟡 M29. The files `make_default_store` must copy are not named - Severity: Major
* **Sources:** codebase-details-1-24
* **Affected Scope:** Lines 1240-1246
* **Discrepancy Description:**
  * Each block has these files under `z{zoom}/`: `<bx>_<by>.npy`, `.scale.npy`/`.norm.npy` depending on the quantizer, and `.invn.npy` (`codec_store.py:28`, `compress.py:159-166`).
  * `blocks.jsonl` entries may carry `crop`.
  * `_fit_sample_*.npy` files (`compress.py:56`) must be left out.
* **Rationale & Recommendation:** List the copy patterns explicitly.

---

### 🟢 N1. The `codec:` key is not new - Severity: Nit
* **Sources:** implementation-readiness-1-21, codebase-details-1-33, style-1-3
* **Affected Scope:** Lines 925-926
* **Discrepancy Description:** "the new `codec:` key, as today" contradicts itself. The key already exists (`configs/deploy.yaml:3`, `Makefile:37`).
* **Rationale & Recommendation:** Drop "new". The style reviewer rated this Major; it is triaged to Nit because the meaning is clear from the code.

### 🟢 N2. Placeholder spellings are inconsistent - Severity: Nit
* **Sources:** implementation-readiness-1-20, style-1-13
* **Affected Scope:** Lines 873, 890, 938
* **Discrepancy Description:** The same file appears as `vienna_<layer>`, `vienna_full_lb20YY` and `vienna_lb20YY`.
* **Rationale & Recommendation:** Use one placeholder throughout, and say that the write allowlist resolves it in 5.1.

### 🟢 N3. The skills the plan cites do not exist in the repo - Severity: Nit
* **Sources:** implementation-readiness-1-22, codebase-details-1-34
* **Affected Scope:** Lines 867, 921, 1295-1300
* **Discrepancy Description:** The "notebooks" and "makefile" skills are not in the repo; only `.agents/skills/huggingface-gradio/` exists. Item 40 is conditional ("if one exists upstream").
* **Rationale & Recommendation:** Name the candidate skills or their paths.

### 🟢 N4. Small unstated parameters - Severity: Nit
* **Sources:** implementation-readiness-1-23
* **Affected Scope:** Lines 959-962, 1151-1152, 1255-1256
* **Discrepancy Description:**
  * The byte order and dtype of `w` are not stated.
  * The 503 retries have no maximum count.
  * The raw-store refusal in `publish_store.py` has no size threshold.
* **Rationale & Recommendation:** State each value.

### 🟢 N5. Two geometry models overlap - Severity: Nit
* **Sources:** codebase-details-1-25
* **Affected Scope:** Lines 959-960, 971
* **Discrepancy Description:** `api.GEOMETRY` (`api.py:101`) also checks `window_px` and `core_px`, which the new `Geometry` model leaves out.
* **Rationale & Recommendation:** Reuse `api.GEOMETRY` or reconcile the two.

### 🟢 N6. The v1 default geometry conflicts with the test world - Severity: Nit
* **Sources:** codebase-details-1-26
* **Affected Scope:** Line 971
* **Discrepancy Description:** The v1 default `(zoom, 16, 8)` conflicts with `tests/app/world.py:53` (`block_tiles=1`), so a v1 session in the app tests would be refused.
* **Rationale & Recommendation:** Plan the change to the test helper.

### 🟢 N7. The `app` dependency group only needs one new package - Severity: Nit
* **Sources:** codebase-details-1-28
* **Affected Scope:** Lines 1192-1196
* **Discrepancy Description:** Every dependency the plan lists except `huggingface-hub` is already a project dependency (`pyproject.toml:9-20`).
* **Rationale & Recommendation:** Reduce the `app` group to `huggingface-hub`.

### 🟢 N8. Dockerfile already sets `SATFINDER_DATA_DIR` - Severity: Nit
* **Sources:** codebase-details-1-29
* **Affected Scope:** Line 1263
* **Discrepancy Description:** The Dockerfile already sets `SATFINDER_DATA_DIR=/data` (line 21), and its header comment mounts `/data:ro`, which conflicts with "writable".
* **Rationale & Recommendation:** Update the header comment and drop the duplicate setting.

### 🟢 N9. `huggingface_hub` is already allowed by the import guard - Severity: Nit
* **Sources:** codebase-details-1-30
* **Affected Scope:** Lines 1539-1540
* **Discrepancy Description:** The guard bans only torch, timm, cv2, torchvision and pyvips (`tests/test_online_imports.py:29`).
* **Rationale & Recommendation:** Reword the test item to say the package is already allowed.

### 🟢 N10. `HeatTiles.clear()` scope and query-id re-registration - Severity: Nit
* **Sources:** codebase-details-1-32
* **Affected Scope:** Lines 1113-1115
* **Discrepancy Description:** `_samples` and `_coarse` are also cached by `id(store)` (`heat_tiles.py:67,110`). After a swap, old query ids return 404.
* **Rationale & Recommendation:** Make `clear()` cover these caches, and have the viewer re-register its heat query after a swap.

### 🟢 N11. Circular import risk - Severity: Nit
* **Sources:** codebase-details-1-35
* **Affected Scope:** Lines 1053-1054
* **Discrepancy Description:** `Variant` lives in `api.py:110`, and `api.py` would import `runtime.py`, which returns `Variant`.
* **Rationale & Recommendation:** Move `Variant` out of `api.py`.

### 🟢 N12. Existing code the plan should reuse - Severity: Nit
* **Sources:** codebase-details-1-36
* **Affected Scope:** Items 3, 28, 51, 57, 58; `block_set_id`; `pilot-years`
* **Discrepancy Description:**
  * The viewer already has a session index, list, new/delete and `blockSet` (`index.html:219,265-271,548-553`), so item 28 should say "extend", not create.
  * `/api/heatmap` (`api.py:231-279`) is neither gated nor mentioned.
* **Rationale & Recommendation:** Reuse:
  * `imagery/mosaic.read_mosaic` and `wmts.tile_path` in item 3;
  * `FeatureStore.restrict` (`store.py:79`) for the subset stores in tests 51 and 57;
  * the `raw` fixture (`tests/features/test_codec_store.py:25`) in test 58;
  * the `fit_provenance` encoding for `block_set_id`;
  * the existing Makefile `data`/`extract` targets in `pilot-years`.

### 🟢 N13. "Settled … by measurement" overstates - Severity: Nit
* **Sources:** style-1-10
* **Affected Scope:** Line 794
* **Discrepancy Description:** Q1 and Q2 are author decisions informed by measurement.
* **Rationale & Recommendation:** Write "settled during implementation, from measured results".

### 🟢 N14. The phase-parallelism sentence is redundant and miscounts phases - Severity: Nit
* **Sources:** style-1-11
* **Affected Scope:** Lines 781-783
* **Discrepancy Description:** "start at once and in parallel" repeats one idea. "five phases" is unclear: the diagram shows 5, 6, 7a, 7b and 8, which is four numbered phases.
* **Rationale & Recommendation:** Write "Phases 5, 6 and 7a can run in parallel", and count the phases correctly.

### 🟢 N15. Redundant "not online" - Severity: Nit
* **Sources:** style-1-12
* **Affected Scope:** Line 823
* **Discrepancy Description:** "Offline script (…; not online)" says the same thing twice.
* **Rationale & Recommendation:** Drop "not online".

### 🟢 N16. The new help text is not given - Severity: Nit
* **Sources:** style-1-15
* **Affected Scope:** Lines 1144-1145
* **Discrepancy Description:** "no longer mentions Alt or Shift as the only way" does not say what the help line should say.
* **Rationale & Recommendation:** Quote the new help text.

### 🟢 N17. "The notebook shows the comparison" cannot be verified - Severity: Nit
* **Sources:** style-1-16
* **Affected Scope:** Lines 885-886
* **Discrepancy Description:** No notebook output is named.
* **Rationale & Recommendation:** Name the output table and its columns.

### 🟢 N18. "Measure everything" is vague - Severity: Nit
* **Sources:** style-1-17
* **Affected Scope:** Lines 1312-1314
* **Discrepancy Description:** The step does not say what to measure.
* **Rationale & Recommendation:** Point to the quantities listed in item 41.

### 🟢 N19. The "about 45 %" share is imprecise - Severity: Nit
* **Sources:** style-1-18
* **Affected Scope:** Line 1364
* **Discrepancy Description:** The figure is 178/400 for `lb2022` but 166/400 (about 42 %) for `lb2023`.
* **Rationale & Recommendation:** Report the share measured in step 5.4 for the chosen layer, with its count.

### 🟢 N20. Vague documentation-cleanup items - Severity: Nit
* **Sources:** style-1-19
* **Affected Scope:** Lines 1381, 1388, 1389
* **Discrepancy Description:** The status-line conflict is not named, "about 165 lines" helps no decision, and "reduced to what the README needs" is vague.
* **Rationale & Recommendation:** Name the conflicting entries, drop the line count, and point to the Non-Goals wording.

### 🟢 N21. Grammar and a vague reference - Severity: Nit
* **Sources:** style-1-20
* **Affected Scope:** Lines 1557-1559
* **Discrepancy Description:** "Every new module … and the compatibility rule have tests" should use "has". "Each branch listed above" points nowhere precise.
* **Rationale & Recommendation:** Correct the verb, and write "each case listed in items 50-61".

### 🟢 N22. "The synthetic world" is unexplained - Severity: Nit
* **Sources:** style-1-21
* **Affected Scope:** Line 1448
* **Discrepancy Description:** The term is unexplained shorthand.
* **Rationale & Recommendation:** Name the fixture (`tests/app/world.py`).

### 🟢 N23. "Recruiter scenario" naming - Severity: Nit
* **Sources:** style-1-22
* **Affected Scope:** Lines 1333, 1561
* **Discrepancy Description:** The test is named after its audience, not what it does.
* **Rationale & Recommendation:** Optional: rename it to "showcase-and-train scenario".
