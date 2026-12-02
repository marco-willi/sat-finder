# Implementation Readiness Report, Round 2 (final)

**Target:** `/workspace/docs/designs/publish_demo.md`
**Range:** DetailedRange, lines 863-1682 (`## Detailed Implementation Plan` to the end). Lines 1-862 were read for context; spec findings are listed only where the spec and the plan contradict each other.
**Stage:** EGM Stage 9 (Implementation Readiness Test), round 2 of 2
**Standard:** `/home/vscode/.claude/plugins/cache/egm/egm/0.1.0/resources/document_standards/implementation-readiness-standard.md` (readiness and codebase lenses); the style lens used no standard
**Inputs:** round-1 findings in `/workspace/implementation_readiness_report.md` (old item numbers) and resolutions in `/workspace/goldfish_review_report.md`

## Reviewer Status

| Reviewer | Status |
| --- | --- |
| `egm-implementation-readiness` (IR) | completed |
| `egm-codebase-details` (CD) | completed |
| `egm-style` (ST) | completed |

Coverage notes:
- IR and CD read the code that the plan touches.
- ST read the target, both round-1 reports and `AGENTS.md`, and grepped the brief, the PLAN and the Makefile.
- No reviewer read `docs/compression_benchmark.md`, `docs/insid3.md`, `docs/migration.md` or the gradio SKILL.md in full. Each reviewer said that none of its findings depends on those files.

Severity rule: when reviewers rated a finding differently, this report uses the highest rating, with one exception that is noted. Line numbers refer to the current target file. Item numbers are the new ones (1-48) unless a finding says "old".

The synthesizer checked three code facts directly before writing:
- `codec_store.py:28`: the `data` payload suffix is empty.
- `build_eval_dataset.py:164`: the builder writes `<cat>.geojson` into the area directory.
- Target lines 999, 1062 and 1564 disagree about whether the Dataset is public.

---

## Round 1 status

Old IDs are the ones in `/workspace/implementation_readiness_report.md`.

| Old ID | Status | Note (current lines) |
| --- | --- | --- |
| B1 phase order, presets placeholder | Resolved | 7a runs first (868-875). `presets: []` plus `.gitkeep` (925-931, 1457-1464). The Phase 6 e2e dependency that remains is new finding M3. |
| B2 `data/default` in the build | Resolved | 1014-1015, 1032-1034, 1102-1106, 1134-1135, 1651. |
| B3 bench tooling for the G1 gate | Partly | Item 26 (1245-1259) and step 5.5 (1354-1367) were added. Still open: the seed split, the hit rule and the meaning of `--store`. Some of the flags already exist. See B3 and M6. |
| B4 `mark_visible_pools` inputs and outputs | Resolved | 1176-1200. A new file-name collision is B2. |
| B5 SQLite v4 migration | Resolved | Removed. The export stays at v1 (1402). |
| M1 step 5.1 order | Partly | Ordered commands at 1151-1161. Step 5.2 has no commands, and the 5.1.2 fallback is unsafe (M9, M17). |
| M2 raw store chosen by file age | Partly | `--raw` was added, but it duplicates the existing `--source`, and the Make targets pass neither (B3, M9). |
| M3 two writers of `deploy.yaml store:` | Resolved | 1346-1348. |
| M4 7a default area, Space id | Partly | The "provisional inner-city block set" (928-929) is not pinned. There is no Space repo id and no command that makes the Space public (N16). |
| M5 default-store directory name | Resolved | `<schema_id>__default` everywhere (984, 1075, spec 345). |
| M6 gate semantics | Partly | `async run` is defined (1412-1415). The endpoint wiring is still missing (M15). |
| M7 holder and loader API | Still open | `current() -> Variant \| None` and the progress source (M1). |
| M8 download path | Resolved | 942-946. |
| M9, M20-M23 model cache, cancellation | Removed (A2, A3) | No stale references remain (IR checked). |
| M10 `check_compatibility` | Partly | Raise-only is settled (1394-1400). Still open: where `SessionMismatchError` lives, and the preset load path (M20). |
| M11 result cache, response fields | Partly | The LRU is gone. The fields behind "N similar spots, T s" (1512) are undefined (N16). |
| M12 eval filter enforcement | Still open | `EvalSet.validate()` takes no arguments. Hidden pools stay in `objects` (M18). |
| M13 `layer` key clash | Resolved | `imagery_layer` (1212-1213). |
| M14 `default_eval_path` location and callers | Resolved | 1216-1221. Matches the code. |
| M15 e2e and bench workload | Partly | The idle tile p95 was added (1590). The click coordinates and the `--url` workload are open (N12). |
| M16 Docker and Make commands | Still open | `COPY` destination (1010-1011), `--cold` (1668), `space-push` file list (1032) (M19). |
| M17 `app.py` override behaviour | Partly | `test_app_entry` was added. Still unstated: `SATFINDER_FEATURES` and `SATFINDER_PRELOAD` (N13). |
| M18 test gaps | Partly | Still missing: a test for the `publish_store` raw-store refusal. The empty-block-list test has no spec (N14). |
| M19 `core.md` rows timing | Partly | The rows come earlier now, but some rows are duplicated or stale (N1). |
| M24 `create_app` callers | Resolved | 959-965. CD confirmed that the caller list is complete. |
| M25 viewer v1 format | Resolved | 1518. |
| M26 `test_smoke.py:31-32` | Resolved | 1338-1341. |
| M27 `make serve` region | Partly | It now contradicts itself between `REGION` and `SERVE_REGION` (M22). |
| M28 fit provenance key | Partly | `compress.py` is missing from the item 30 header, and the signature and caller changes are missing (M12, N9). |
| M29 default-store file list | Partly, now wrong | The copy pattern misses the main payload (B1). |
| N1 `codec:` "new" | Resolved | 1318-1319. |
| N2 placeholder spellings | Partly, worse | Four spellings now (M26). |
| N3 | Resolved | |
| N4 `publish_store` size threshold | Partly | Still missing (1004-1005) (N16). |
| N5, N6 | Removed (A4) | |
| N7, N8, N9, N11 | Declined (D5, D6) | Not made worse. |
| N10 heat-tile ids | Resolved | Item 16 (1093-1100). |
| N12 reuse, `/api/heatmap` | Partly | N11, N15. |
| N13 "settled … by measurement" | Still open | 887 (N2). |
| N14 phase count | Resolved | |
| N15 "not online" | Still open | 1178 (N3). |
| N16 help text not quoted | Still open | 1486-1487 (N3). |
| N17 notebook output | Partly | 1286-1287 names no table (N3). |
| N18 "Measure everything" | Still open | 1065-1066 (N3). |
| N19 "about 45 %" | Still open | 1199, 1606 (N3). |
| N20 PLAN cleanup | Still open | 1624-1632 (N3). |
| N21 "each branch listed above" | Partly | 1660-1661 (N3). |
| N22, N23 | Resolved | |

**Round 1 tally:**
- Blockers: 4 of 5 resolved; B3 partly resolved.
- Majors: 13 of 29 resolved or removed, 13 partly resolved, 3 still open (M7, M12, M16).
- Nits: 8 of 23 resolved or removed, 4 declined, 5 partly resolved, 6 still open.

---

## Summary

**New findings: 4 Blockers, 28 Majors, 17 Nits.** Several of the new findings absorb round-1 items that are partly resolved or still open, as the table shows.

Settled scope was not contested: author decisions A1-A5, the C1 licence answer and the B5 defaults. Declined items D3-D6 were not re-raised, and no reviewer found them made worse. IR found no leftover references to the removed concepts: the model cache, `fit_id`, cancellation, busy 409/503, format v2, `background_blocks`, migration v4 and the result LRU. The remaining 503 (phase `starting`) and 409 (zoom mismatch) are intentional.

---

## Blockers

### B1. The default-store copy pattern skips the main payload array
* **Reviewer:** CD (center.json part also IR)
* **Lines:** 1076-1078 (item 14)
* **Problem:**
  * The plan copies `z18/<bx>_<by>.*.npy`.
  * In the code, the `data` payload has an empty suffix (`codec_store.py:28`). It is written and read as `<bx>_<by>.npy` (`compress.py:159-161`, `codec_store.py:43`).
  * The glob therefore matches only `.scale`, `.norm` and `.invn`. The default store opens, but preload and search fail.
  * The `codec_store.py:3-5` docstring that round 1 relied on is misleading on this point.
* **Fix:**
  * Copy the exact names `z{zoom}/<bx>_<by>.npy` and `z{zoom}/<bx>_<by>.{scale,norm,invn}.npy`. Do not use a prefix glob: `1_2*` also matches `1_23.npy`.
  * Copy `center.json` next to `center.npy` (`fit_center.py:36`).
  * Add a test that runs one search on the copied store.

### B2. `eval-data` overwrites the visibility filter file
* **Reviewer:** CD
* **Lines:** 1195 (item 22 output), 1228-1230 (item 24 `filter_file`), spec 322
* **Problem:**
  * `build_area` writes `out/<cat>.geojson` for every category (`build_eval_dataset.py:164`).
  * With the category `swimming_pool_visible`, the builder's output is the same file as the `filter_file` input, once the area directory follows the layer path of item 23.
  * The first `eval-data` run replaces the filter with a file that has no `visible` or `blue_share` properties.
* **Fix:** name the script output `pool_visibility.geojson` and `pool_visibility.meta.json` in items 22 and 24 and in spec 322.

### B3. Items 26 and 30 add flags that already exist
* **Reviewers:** CD, IR (NEW-12, N-i)
* **Lines:** 1160, 1242-1243, 1256-1257, 1305
* **Problem:**
  * `--variants` already exists in `bench_retrieval.py:41` and `bench_classification.py:49`.
  * `--n-objects` already exists in `bench_retrieval.py:43`. `bench_classification` counts labels with `--ns` and has no use for `--n-objects`.
  * `fit_center.py:25-27` and `compress_store.py:29-31` already pin the raw store with `--source`.
  * Adding the same option string to argparse again raises "conflicting option string", and a new `--raw` would duplicate `--source`.
* **Fix:**
  * Item 26: "use the existing `--variants pca256_int8`; `bench_retrieval` `--n-objects 1`; `bench_classification` `--ns 2`".
  * Item 30 and step 5.1.4: use `--source`.
  * Item 25: name the new `build_eval_dataset.py` flag `--source` as well.

### B4. Preset discovery cannot reuse a trained classifier without a `session_service` change
* **Reviewers:** CD (N-B4), IR (NEW-15)
* **Lines:** 1422-1431, 1450 (items 36-37); spec 142-146, 453-455, 493-495
* **Problem:**
  * `session_service.discover()` always trains its own classifier (`session_service.py:122-123`) and takes no scorer.
  * `/api/discover` calls it directly (`api.py:367`) and never uses `Variant.classifier`. Only `/api/heatmap` and `/api/heat/query` use it (`api.py:247,304`).
  * `Variant.clf_cache` holds 8 entries (`api.py:140`), so visitor classes would evict the preset classifiers.
  * Together these make "no training on request" (spec section 5) unbuildable. Auto-search would also train twice per label change.
* **Fix:**
  * Add `src/satfinder/app/session_service.py` (Modify): `discover(..., scorer=None)` uses the given trained retriever and skips training.
  * Item 37: `/api/discover` and `/api/compare` get the classifier from `v.classifier(...)`.
  * `PresetRegistry` keeps its own map `{(variant, name): classifier}`, filled by `train(variant)` and kept out of the LRU.

---

## Majors

### Phase ordering and buildability

**M1. `StoreHolder` holds one variant, and phase and progress have no owner.** (IR NEW-1, CD N-M1, N-M10; old M7)
* **Lines:** 937-953, 959-971, 991-994
* **Problem:**
  * `current() -> Variant | None` cannot serve `serve.py --features a b`.
  * The existing test `tests/app/test_api_discover.py:273-296` (per-variant routing, 404 for an unknown variant) would break.
  * `create_app(holder, …)` receives no phase or progress source.
  * `snapshot_download` has no progress callback, so "bytes done / total" has no method.
* **Fix:**
  * `StoreHolder` owns `phase`, `progress: tuple[int, int] | None` and `variants() -> dict[str, Variant]`, with `current(name=None)`.
  * The Loader writes phase and progress onto the holder. Progress comes from polling the on-disk size of the target directory against the sizes reported by `HfApi().list_repo_tree`.
  * State who sets `loading`, `ready` and `full`.

**M2. Phase 7a breaks `tests/app/test_api.py:47` and fixes it only in Phase 6.** (IR NEW-2, CD N-M2)
* **Lines:** 969-970, 1108-1132, 1539-1540
* **Problem:** the test asserts `/api/health == {"status": "ok"}`. Item 5 (Phase 7a) changes that body, but the test update sits in item 41 (Phase 6).
* **Fix:** move the update into item 18, or keep `"status": "ok"` as an extra field.

**M3. The Phase 6 outcome depends on Phase 7b and on presets that do not exist yet.** (IR NEW-3, ST B-M12, CD N-M15)
* **Lines:** 1552-1554, 1654, 1571-1581, 1575-1576
* **Problem:**
  * The "new flow" e2e scenario is added in item 42 (Phase 7b).
  * The showcase is hidden while `presets: []` (1513-1514).
  * Item 40 breaks the existing scenario: `#find`, `#selection` and `#cmp` move into the Advanced panel, the `"classifier"` wording changes, and auto-search changes the iteration counts (`e2e_ui.py:61,84,110-131`).
  * The existing scenario reads `/api/sessions/{sid}`, which needs SQLite (`e2e_ui.py:164`), so it cannot run on the Space.
* **Fix:**
  * Add a Phase 6 item that adapts the existing scenario. The Phase 6 outcome becomes "the adapted existing scenario passes locally".
  * The Verification "Build" showcase applies from step 7b.1 on.
  * Skip the SQLite assertion when sessions are disabled.

**M4. Phase 7a uses tools that only Phase 7b adds.** (IR NEW-4, ST B-M11)
* **Lines:** 1035 (item 11 `e2e-space`), 1052-1053 (item 13), 1061-1067 (step 7a.3)
* **Problem:** `e2e_ui.py --url` (item 42) and `bench_discover.py --url --concurrency` (item 43) are both Phase 7b items, but Phase 7a needs them.
* **Fix:** move the `--url` part of item 42 and all of item 43 before step 7a.3, or drop the concurrency p95 from step 7a.3 and item 13 and add `e2e-space` in Phase 7b.

**M5. Option-2 work is scattered, step headings are missing, and there is no selector.** (IR NEW-8, ST B-M2, B-N1)
* **Lines:** 927-929, 938, 983-985, 1014-1015, 1033-1034, 1056, 1069, 1114-1122
* **Problem:**
  * Items 1-13 sit under no step. There is no 7a.1 or 7a.2.
  * Step 7a.4 lists only items 14-17, but option-2 clauses also live in items 3, 4, 6, 9, 11, 13 and 18.
  * "The trial of option 2" (928) names no measurement.
  * Nothing says how the app knows which option is active.
* **Fix:**
  * Add "Step 7a.1 — Build (items 1-12)" and "Step 7a.2 — Docs skeleton (item 13)".
  * Step 7a.4 lists items 14-17 plus the option-2 clauses of the items above.
  * State the selector: "option 2 is active if and only if `deploy.yaml` has `default_store`".
  * Either add an option-2 cold-start measurement or reword line 928.

**M6. The G1 pool gate cannot run as written.** (IR NEW-6, CD N-M4, N-M5, ST B-M7; old B3)
* **Lines:** 1254-1259, 1272-1273, 1354-1367; spec 113-118, 192
* **Problem:**
  * G1 draws seeds from the test split. The harness draws them from the train split and ranks test-split patches (`harness.py:44-56`, `bench_retrieval.py:60`). With test-split seeds, the seed pool's own patches fill the top 10.
  * "Top-10 result" is undefined against the bench's patch-level P@k.
  * `--store` means the deploy store in step 5.5 and the raw store in item 27.
  * When no variant is found, `load_variants` silently builds one (`bench.py:93-102`), so the gate could run on a store other than the frozen one.
  * The bench reports a mean, not a median, and covers one area per run.
  * The trained-finder branch has no pass threshold.
  * Line 1364 says the showcase criterion "replaces" the one-click criterion, although it already exists in G1.
* **Fix:**
  * Pick the seed split and amend G1 to match, or exclude the seed object's patches from the ranking.
  * Define a result as one NMS candidate and a hit as overlap with an object.
  * `--store` is the raw schema id. Resolve the variant with `find_variant_dir`, with `build=False`.
  * Add a median output and loop over the 4 areas.
  * Trained-finder pass: median P@10 ≥ 0.7 in at least 3 of 4 areas.

**M7. The `make_preset.py` showcase check has no labels outside the eval areas.** (IR NEW-7, CD N-M6)
* **Lines:** 1464-1477, 1546-1548
* **Problem:** `discover` ranks the whole city, but FMZK polygons are cached only for the 4 eval areas.
* **Fix:**
  * Count only cards inside the showcase box's eval area, or limit discovery to that area through a specified parameter.
  * Add a `--labels <geojson>` argument so tests can inject labels.
  * Take the category from the preset instead of hard-coding it.

**M8. `deploy.yaml` requires `dataset.revision` before it can exist.** (IR NEW-14)
* **Lines:** 917, 1118, step 7a.3
* **Problem:** the revision exists only after `make publish-store` in step 7a.3, yet `test_deploy` validates the file during Phase 7a.
* **Fix:** make the field `revision: str | None`. `None` refuses to start on the Space unless `SATFINDER_NO_DOWNLOAD=1` is set. Step 7a.3 pins the revision before `space-push`.

**M9. The Phase 5 Make targets cannot work as written, and step 5.2 has no commands.** (IR NEW-9, CD N-M8)
* **Lines:** 1290-1323
* **Problem:**
  * `REGION ?= vienna_pilot_inner` is global (`Makefile:23`), so a second `?=` or a target-specific `?=` has no effect.
  * `data-vienna` hard-codes `vienna_full`, which is `lb2024` (`Makefile:30-31`), so nothing downloads the summer city.
  * `build-vienna` and `pilot-years` cannot compute the raw schema id, which is a hash (`schema.py:81-89`).
* **Fix:**
  * Add `BUILD_REGION ?= vienna_full` and pass it to `data-vienna` and `build-vienna`.
  * Add a helper that prints a region's raw schema id.
  * List the step 5.2 commands in order.

**M10. `check_region_layer` cannot run at boot under option 1.** (IR NEW-10, CD N-M9)
* **Lines:** 979 (item 6)
* **Problem:** with the blocking start, the store is not on disk when `app.py` boots.
* **Fix:** run the check in the Loader after `open_store`, setting `degraded` on a mismatch (under option 2, also at boot for the default store). Add a test case.

**M11. Script tests have no import mechanism.** (IR NEW-11, CD N-M13)
* **Lines:** 1129-1132, 1335, 1546
* **Problem:**
  * `scripts/` is not a package, `tests/scripts/` does not exist, and pytest sets no `pythonpath` (`pyproject.toml:90-92`).
  * Item 22 also imports from `build_eval_dataset.py`, which pulls in `cv2` and network calls.
* **Fix:** either move the logic into `src/satfinder/` modules behind thin CLIs, or add `pythonpath = ["scripts"]` and `tests/scripts/__init__.py`. Stub `building_overlap` in tests.

**M12. Some file paths and Create/Modify tags are wrong.** (IR NEW-13, CD N-M12, N-N10)
* **Lines:** 1082, 1300-1309, 1332, 1342-1344
* **Problem:**
  * Item 30 changes `src/satfinder/features/compress.py` (`fit_provenance`), but that file is not in its heading.
  * `tests/features/test_compress.py` does not exist. The provenance test is `tests/features/test_codec_store.py:185`.
  * `tests/eval/test_bench.py` does not exist, so it is Create.
  * The `make default-store` target is missing from item 11.
* **Fix:** correct each path and tag.

### API and runtime

**M13. The Dataset is both private and public.** (IR NEW-5, CD N-M3, ST B-M1)
* **Lines:** 999, 1062, 1564; spec 826
* **Problem:**
  * Step 7a.3 says "private until 7b.3".
  * Item 8 and the C1 answer say the Dataset is public.
  * No `HF_TOKEN` path is planned, so a private Dataset would make the 7a.3 trial fail.
* **Fix:** delete "(private until 7b.3)". Only the Space is private until step 7b.3.

**M14. The scope of the 503 and the `/api/info` response during `starting` are undefined.** (IR NEW-16, CD N-M10, N-N3)
* **Lines:** 959-971
* **Problem:**
  * "Search endpoints" are not listed.
  * `/api/info` reads `first.info()` (`api.py:176-229`), which does not exist while there is no store.
  * `HTTPException(503, {...})` wraps its body in `detail`, so the test's `{"phase": "starting"}` would not match.
* **Fix:**
  * List the endpoints that answer 503.
  * Define the `starting` body of `/api/info`: static fields plus `phase`.
  * Return the 503 with `JSONResponse`.

**M15. The async gate is not wired to the endpoints.** (IR NEW-17, CD; old M6)
* **Lines:** 1410-1416, 1443-1445
* **Fix:**
  * State that the discover, compare, topk, heat/query and preset-discover endpoints become `async def` and `await gate.run(...)`.
  * Prune old `latest[]` entries.
  * State whether `exclusive()`, which the Loader thread calls, is synchronous.

**M16. `upload_large_folder` cannot do what item 8 says.** (CD N-M11)
* **Lines:** 1001-1004
* **Problem:** in the locked `huggingface-hub` 2.4.0, `upload_large_folder` takes no `path_in_repo` and returns no commit sha.
* **Fix:** use `upload_folder(path_in_repo=schema_id)`, which returns a `CommitInfo`. Or upload `features/` with `allow_patterns=f"{schema_id}/**"` and read the sha from `repo_info`.

**M17. The step 5.1.2 fallback overwrites the `lb2024` pilot eval set.** (CD N-M7, IR N-d)
* **Lines:** 1156-1158
* **Problem:** `make eval-data` writes `<data>/eval/pilot/` from the newest raw store (`Makefile:45-46`, `build_eval_dataset.py:137,230`). At that point the newest raw store is the summer pilot store.
* **Fix:** either have `mark_visible_pools.py` call `fetch()` itself, or add a `--fetch-only` mode. Or drop the fallback, since the cache already exists.

**M18. The eval filter cannot be enforced as written.** (CD N-M16, IR; old M12)
* **Lines:** 1206-1215
* **Problem:**
  * `EvalSet.validate()` takes no arguments and runs on load (`datasets.py:243,319`), so it cannot see the filter meta file.
  * Hidden pools stay in `objects` (`build_eval_dataset.py:162`) and can become seeds.
* **Fix:**
  * Run the layer check in `build_area`.
  * Drop filtered-out pools from `objects[cat]`.
  * State the default of `filter_property`.

**M19. The Docker and Make commands are still incomplete.** (CD N-M17, IR, ST; old M16)
* **Lines:** 1010-1011, 1032, 1668
* **Problem and fix:**
  * The `COPY` line has no destination. Use one line per directory, for example `COPY configs/presets/ configs/presets/`.
  * Make parses `--cold` as its own option. Use `COLD=1` instead.
  * "The app files" is not a list. List the `space-push` files explicitly.

**M20. `PresetRegistry.load` has no schema, but the tests expect a zoom refusal at load.** (CD N-M14, IR; ST B-N15; old M10)
* **Lines:** 1422, 1430-1431, 1536-1538, 1396
* **Problem:**
  * `load` cannot run `check_compatibility` without a schema, and under option 1 there is no store at load time.
  * "Fails the load" does not say whether the app aborts or skips the preset.
  * `SessionMismatchError` does not exist yet (only `SchemaMismatchError`, `schema.py:27`).
* **Fix:**
  * Run the check in `train(variant)`, and state whether a mismatch skips the preset or sets `degraded`.
  * Name the module and base class of `SessionMismatchError`.

### Spec-plan consistency and wording that can be read two ways

**M21. The retry count differs between spec, plan and test.** (ST B-M3, IR N-b)
* **Lines:** 943-944, 1112; spec 374
* **Problem:** "3 tries" (spec) is not "retried 3 times" (plan, which means 4 attempts).
* **Fix:** use one wording in all three places. Make the backoff injectable so the test does not sleep 85 s.

**M22. `serve` names two different variables in item 11.** (ST B-M4, IR N-a, CD N-N1)
* **Lines:** 1036-1039
* **Fix:** use `SERVE_REGION ?=` (empty by default) and pass `--region` only when it is non-empty.

**M23. "Waiting for another search…" has two different triggers.** (ST B-M6, IR N-h)
* **Lines:** 1495-1496; spec 229, 517
* **Problem:** the spec says "while queued", which the browser cannot detect. The plan says "pending for more than 1.5 s".
* **Fix:** use the plan's rule in the spec section 7 and in CUJ 3.

**M24. `share` means three things in item 22.** (ST B-M8)
* **Lines:** 1180-1181, 1195-1198
* **Problem:** the flag, the per-pool value and the threshold all use the word, and `share_min` is used but never defined.
* **Fix:** use `--share-min`, the per-pool property `blue_share`, and the meta keys `s_min`, `v_min`, `share_min`.

**M25. Adjusted colour limits cannot reach the eval rebuild.** (ST B-M9)
* **Lines:** 1189-1192, 1321-1322, 1350
* **Problem:** item 22 lets the author change `s_min` and `v_min`, but `make pool-visibility` and step 5.4 pass neither value.
* **Fix:** add `S_MIN`, `V_MIN` and `SHARE_MIN` to the target. In step 5.4, pass the values recorded in `docs/imagery_refresh.md`.

**M26. One placeholder has four spellings.** (ST B-M10, IR, CD N-N11; old N2)
* **Lines:** 1227, 1273, 1292, 1351, 1356; spec 301, 341, 323
* **Fix:** use `<layer>` everywhere (for example `vienna_full_<layer>.yaml`), and define it once in step 5.2 as the Q1 answer.

**M27. The 60 s limit of the cold e2e run has no stated start point.** (ST B-M13)
* **Lines:** 1579-1580, 1668-1669; spec 128-133
* **Fix:** time each step from page-ready. With `--cold`, also check the time from wake-up to the first search answered against G1's cold-start limit.

**M28. Status codes and response shapes are open.** (ST B-M15, IR N-f, N-g)
* **Lines:** 1116, 1446-1448, 1451-1452, 1543-1544; spec 476
* **Problem and fix:**
  * "413 or 422" cannot be asserted in a test. Use 413 for the body size and 422 for counts and box size.
  * The spec says the response has `reanchored: true`; the plan returns `status: "reanchored"`. Align the spec to the plan.
  * At 1116, "recorded store id" cannot tell the default store from the full store, because they share a schema id. Assert on `n_blocks` instead.

**Also raised (ST B-M14):** step 7b.3 adds "with option 2, the same run during `loading`" (1674), which is not a G1 criterion. Either add it to G1 "Search time" or mark it "recorded, not a gate". This report counts it under M27, since both concern the gate's timing definitions.

---

## Nits

* **N1 `core.md` rows** (IR N-j, CD N-N5, ST B-N4; old M19), lines 877-878, 900-902, 1143-1149, 1380-1387:
  * `datasets.py` is already listed at `core.md:21`; extend that row instead of adding one.
  * Add `fit_provenance`, `fit_center.py` and `compress_store.py`.
  * Update the stale "Persistence v1→v3" row and the "Variant switch (app)" row.
  * Reword the intro as "add or change core logic".
* **N2 Phase-intro wording** (ST B-N2, B-N3, B-N5; old N13):
  * Line 887 "settled … by measurement" is wrong: Q1 and Q5 are author picks.
  * Lines 895-896 omit `docs/migration.md` as the place for Q5.
  * Line 898 "(can start now)" should be "(no dependency on Phase 5)".
* **N3 Wording carried over from round 1** (ST, IR; old N15-N21):
  * "Measure everything" (1066) should point to item 13.
  * Drop "not online" (1178).
  * Replace "about 45 %" (1199, 1606) with the measured count.
  * Quote the help text (1486-1487).
  * Name the notebook's output table (1286-1287).
  * PLAN cleanup (1624-1632): name the status-line conflict, drop "about 165 lines", and replace "reduced to what the README needs".
  * "Each branch listed above" (1660-1661) should name the items.
* **N4 Debounce and count wording** (ST B-N10, B-N11): line 1490 should say "300 ms after the last label change". Line 1494 should show the missing counts.
* **N5 UI strings** (ST B-N12): the capitalisation differs between plan 1501-1504 and 1520 and spec 511-512 and 477. The endpoint is written `{name}` in one place and `<name>` (spec 453) in the other. Quote each string once.
* **N6 Hook names** (ST B-N13, B-N14): `on_ready(store)` (947) and `train(variant)` (1427) should use the same name. "job" (1413) is never introduced.
* **N7 Compare request** (IR N-e, CD N-N8, ST): "the compare request" is `DiscoverRequest` (`api.py:380`). Say whether `POST /api/presets/{name}/discover` carries `client_id` and `seq`.
* **N8 Small spec and plan wording** (ST B-N16):
  * CUJ 6's order is wrong: it should be codec fit → compress → freeze.
  * "No new files" (1352) should be "No code changes".
  * Name the concurrency benchmark command (1356-1361, 1567).
  * "An area with FMZK labels" (1474, 1559) should name the four areas.
  * Write "one more Like and two Not" in words (1578).
* **N9 `fit_provenance` signature** (CD N-N2), lines 1306-1309:
  * The function needs an `excluded_areas` parameter, with callers `compress.py:111`, `fit_center.py:195` and `bench.py:100`.
  * The `fit_blocks_sha1` check (`compress.py:127`) still refuses an `lb2024` rebuild with `--exclude-eval all`.
* **N10 Container details** (IR N-l, CD N-N6): give the exact `useradd -u 1000`, `chown` and `USER` lines. Set `HF_HOME` so that `snapshot_download` does not create `features/.cache/`, which could be taken for a store.
* **N11 `/api/heatmap`** (CD N-N7; old N12): it trains classifiers but is neither gated nor removed (`api.py:231-279`).
* **N12 Bench and e2e workload** (CD N-N9; old M15): in `--url` mode, `bench_discover.py` cannot use the local `store.sample_patches` or `sched_setaffinity`. Name the seed source and the tile coordinates. "Click a pool" (1577) needs coordinates or a rule.
* **N13 `app.py` overrides** (IR N-m; old M17): state what `SATFINDER_FEATURES` and `SATFINDER_PRELOAD` do under the new startup. State which phase the app reaches with `SATFINDER_NO_DOWNLOAD=1` under option 2.
* **N14 Tests** (old M18): add the `publish_store.py` raw-store refusal test. Item 14 must specify the empty-block-list refusal that test 1132 asserts.
* **N15 Reuse** (CD N-N10): the class list, new and delete already exist in `index.html:265-271,549-553`. Item 40 should say "extend".
* **N16 Unpinned values** (old M4, N4, M11):
  * the Space repo id;
  * the provisional block set (928-929);
  * the command that makes the Space public (1568);
  * the `publish_store` raw-store size threshold (1004-1005);
  * the response fields behind "N similar spots, T s" (1512).
* **N17 Step-number collision** (ST B-M5, IR N-c), line 1320: "step 5.1 items 1–4" reads as plan items 1-4; write "commands 1–4 of step 5.1". ST rated this Major. The synthesizer rates it a Nit, because the context makes the meaning clear.

---

## Verdict

**Not ready to implement as written. No redesign is needed.**
- All round-1 Blockers except B3 are resolved. The author decisions are applied consistently, and the removed concepts have left no residue.
- The 4 new Blockers are code facts that the revision got wrong. Each is a one- or two-line fix, and all except B4 can be checked against the code in minutes. B4 adds one file (`session_service.py`) to the plan.
- The Majors fall into three groups:
  - Phase gaps (M1-M5): 7a and 6 depend on items from 7b, and an existing test breaks.
  - The G1 pool gate cannot run (M6, M7).
  - Smaller code-fact and spec-plan mismatches.

This was the final audit round. Fix B1-B4, then M1-M6 and M13, before Phase 7a starts. The remaining Majors can be fixed when each phase begins, because each one touches a single item.
