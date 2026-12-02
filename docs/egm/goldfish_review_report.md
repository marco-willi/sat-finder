# Goldfish Annotated Review Report

**Status: resolved** (2026-11-06, auto accept). All 22 PROPOSE FIX items were applied to `docs/designs/publish_demo.md`. The doc was rewritten in one pass and its items were renumbered 1-48 in execution order (7a → 5 → 6 → 7b → 8). The 4 DECLINE items were left as they were.

**Author answers:**
- **C1:** the DINOv3 licence allows publishing the derived features, on condition that DINOv3 is credited. The Dataset is public. The NFR, the Dataset card, the Space card and the README credit DINOv3. No private-Dataset gate.
- **B5:** saturation ≥ 0.25 and value ≥ 0.35 (HSV 0-1) are defaults, set by `--s-min` / `--v-min` and recorded in the meta file. The pilot notebook checks them by eye.
- **C7:** the open questions are renumbered Q1-Q5.

**Corrections made while applying:**
- **B5:** the FMZK key is `FMZK_ID`, not `OBJECTID` (checked in `data/eval/raw/donaustadt/FMZKGEWOGD.geojson`).
- **C8:** `default_eval_path` is in `eval/datasets.py:323`. Its callers are listed in item 23.
- **A1:** the store version is not simply removed from heat-query ids. With option 2, the id also hashes `len(store)` (item 16). The default and the full store share a schema id, and without this `register` would return the default-store query after the swap (`heat_tiles.py:78-84`).
- **A3:** under option 1, search endpoints answer 503 `{"phase": "starting"}` until the store is ready. This is a phase signal, not the busy protocol that A3 removed.
- **A2:** the classifier cache is not cleared at the swap. Each `Variant` already has its own cache (`api.py:111-133`).
- **C10:** core.md rows are added at the start of 7a (runtime), Phase 5 (eval and bench) and Phase 6 (gate, presets, session rule).

**Target:** `docs/designs/publish_demo.md` (`full file`, 1-1577)
**Input:** the action items in `consolidated_review_report.md` (A1-A5, B1-B6, C1-C10, D1-D6), plus the author's decisions of this session:

| Item | Author decision |
| --- | --- |
| A1 | Yes: measure Q7 (cold start on the real Space) before building the swap. |
| A2 | Drop the cached client weights. |
| A3 | Yes: skip superseded searches instead of cancelling them. |
| A4 | Yes: keep only the minimal session rule. |
| A5 | Keep plain random background sampling from the loaded store. No special rule. |

**Intake gap (orchestrator error):** the reviewers received only `AGENTS.md` and `PLAN_IMPLEMENTATION.md`. The design also links these files, and Step 1.3 should have added them:
- `concepts_brief.md`
- `docs/compression_benchmark.md`
- `docs/insid3.md`
- `docs/migration.md`
- `.agents/skills/huggingface-gradio/`

Findings affected by this are marked below. The next review round includes all of these files.

**Code facts checked for this report:**
- **Schema id:** it hashes only the `FeatureSchema` fields (`features/schema.py:81-89`). A codec refit with the same codec name keeps the same schema id.
- **Fit provenance:** it is recorded in `codec.json["fit"]` (`compress.py:75-88`), and `compress.py:126-127` refuses to reuse a store fitted differently.
- **SQLite:** `db.py:70-73` already contains migration v4.
- **Paths:** stores live under `data_dir()/"features"/<schema_id>` (`eval/bench.py:37`). Block payloads are `z18/<bx>_<by>.<name>.npy` plus `.invn.npy` (`codec_store.py:3-5`).
- **Ignore files:** `.gitignore:5` excludes `data/*`, and `.dockerignore` excludes `data`.
- **Makefile:** `make serve` always passes `--region $(REGION)` (`Makefile:52-53`).
- **Figure sources:** the water AP figures come from `docs/compression_benchmark.md:103`, and the 2.3 s figure from `docs/compression_benchmark.md:142`.

**Summary:** 22 PROPOSE FIX, 1 ESCALATE, 0 CONTEST, 4 DECLINE.

---

## Escalated (needs your knowledge)

### [Issue C1] [`egm-design`, `egm-zoom-out`] - Severity: Major
*   **Affected Scope:** [Lines 220-221, 292, 742-744, 1251-1252](docs/designs/publish_demo.md#L742-L744) (NFR Licensing; item 35)
*   **Discrepancy Description:** The design publishes DINOv3-derived embeddings for all of Vienna as an HF Dataset with a "CC BY 4.0" card. It does not say whether the DINOv3 model licence allows redistributing model outputs, or whether the Dataset is public.
*   **Rationale:** This is a legal question that could block the release. It has no owner.
*   ***AI Suggestion:*** ESCALATE
*   ***Justification:*** The answer depends on the licence terms of `vit_large_patch16_dinov3.sat493m` as you obtained it. The repository does not record them. I will not guess a legal reading. The architecture fallback is cheap, so the doc only needs a gate, not a redesign.
*   ***Proposed Edit (if you confirm the gate):***
    *   Location: NFR "Licensing and attribution" (L742-744), and item 35 (L1251-1252).
    *   Change: Add to the NFR: "The DINOv3 model licence is checked for redistribution of derived features before step 7b.2. The result is recorded in `docs/space.md`. If redistribution is not allowed, the Dataset is private and the Space reads it with an `HF_TOKEN` secret; nothing else changes." In item 35, replace "(public, CC BY 4.0 dataset card with attribution)" with "(visibility and licence card per the licence check in the NFRs; the Stadt Wien CC BY 4.0 attribution is always on the card)".
    *   **Question for you:** have you already checked the DINOv3 terms? If so, tell me the outcome and I will write it in directly.

---

## Prioritized Findings & AI Suggestions

### [Issue B1] [`egm-structural`, `egm-design`, `egm-style`] - Severity: Blocker
*   **Affected Scope:** [Lines 534-726](docs/designs/publish_demo.md#L534-L726) (Alternatives Considered)
*   **Discrepancy Description:** About 20 rejections open with "Rejected by author:" and link no record. Some have thin reasons: F says "out of scope for now", and N says "dropped for now".
*   **Rationale:** The standard's Alternatives Rule forbids attributing a rejection to a maintainer without a link.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** Most entries already state the trade-off after the attribution, so the attribution adds nothing. Where the reason lives in the brief, a link is the honest source. (Intake gap: the reviewers could not see the brief's "Alternatives Weighed" section, `concepts_brief.md:217-230`.)
*   ***Proposed Edit:***
    *   Location: every "Reason for Rejection" in L540-714.
    *   Change: Replace "Rejected by author: " with "Rejected: ". Three entries get more text:
        *   **F:** "Rejected: a persistent or upgraded Space costs money every month for a demo with occasional visitors, while a small default area or a measured blocking load covers the first minute at no cost (see §3)."
        *   **N:** "Deferred, not rejected (2026-11-05): it needs a shared codec, a saved-classifier format, a full Graz extraction and stamp masking (Cons above), which is more than the publish path can carry. See `concepts_brief.md` §2-3."
        *   **A:** add "A rebuild costs about 1.5 GPU hours, 23 GB and a rerun of every benchmark; the showcase gains 2.3-2.5× more visible pools (brief §4)."

### [Issue B2] [`egm-implementation-readiness`, `egm-style`, `egm-codebase-details`] - Severity: Blocker
*   **Affected Scope:** [Lines 781-802](docs/designs/publish_demo.md#L781-L802), items 24, 26, 29-33, 36, 60, step 5.3, step 7a.3
*   **Discrepancy Description:** Phase 6 changes `create_app`, but its callers only change in 7a. `pools.json` appears only in 7b.1, while L1121-1124 contradict each other about a placeholder. Phases 5 and 7a both write `deploy.yaml store:`. Phase 7a has no default area.
*   **Rationale:** As written, the phases cannot run in parallel, and Phase 6 does not end in a state that builds and passes its tests.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** A1 already moves the Q7 trial first. Making 7a the first phase fixes the order as well.
*   ***Proposed Edit:***
    *   Location: the phase intro and diagram (L781-792).
    *   Change: New order: **7a (container + Q7 trial) → 6 → 7b**, with Phase 5 in parallel to 7a and 6; 8 last. 7a owns items 29-33 (`pyproject`, `deploy.py`, `deploy.yaml`, `app.py`, `serve.py`) and ends with the startup decision of §3. Phase 6 builds on 7a's `create_app` signature.
    *   Location: item 26 (L1117-1124).
    *   Change: "Created in 7b.1. Until then, `deploy.yaml` has `presets: []`, and 7a creates `configs/presets/.gitkeep` so the Dockerfile `COPY` works. Phase 6 tests use a synthetic preset written by the test fixture."
    *   Location: item 60.
    *   Change: Add "an empty `presets` list is valid".
    *   Location: step 5.3 (L933-935).
    *   Change: "5.3 writes the freeze record into `docs/imagery_refresh.md` only. `deploy.yaml` switches to the summer store in 7b.1, so 7a's `lb2024` settings stay valid until then."
    *   Location: item 31.
    *   Change: Add "for 7a, `default_blocks` is a provisional inner-city block set on `lb2024` (only used if the swap path is chosen); 7b.1 replaces it."

### [Issue B3] [`egm-implementation-readiness`, `egm-codebase-details`] - Severity: Blocker
*   **Affected Scope:** [Lines 1237-1293](docs/designs/publish_demo.md#L1237-L1293) (items 34-39), item 22, the Verification build step
*   **Discrepancy Description:**
    *   `data/` is gitignored, and `space-push` does not upload the default store.
    *   The store directory names disagree: item 34 writes `<out>/<schema_id>/`, but `app.py` opens `<schema_id>__default`.
    *   `snapshot_download(local_dir=SATFINDER_DATA_DIR)` lands outside `features/`.
    *   The files to copy are not named.
*   **Rationale:** A build from a clean checkout, or on the Space, would not find the store.
*   ***AI Suggestion:*** PROPOSE FIX (conditional: this applies only if the Q7 trial keeps the default store; see A1)
*   ***Justification:*** These are path facts that can be checked against the code above.
*   ***Proposed Edit:***
    *   Location: item 34.
    *   Change: Output `data/default/<schema_id>__default/`. Copy:
        *   `schema.json`, `codec.json`, `codec_state.npz`;
        *   `center.npy` if present;
        *   the `blocks.jsonl` lines of the kept blocks;
        *   for each kept block, `z18/<bx>_<by>.*.npy` (payload arrays and `.invn.npy`).

      Checks: opens with `open_store`, same schema id as the source, and byte-identical `codec.json` and `codec_state.npz` (this replaces the `fit_id` check, see A2).
    *   Location: item 22 (Loader).
    *   Change: `local_dir=data_dir()/"features"`. The Dataset path `<schema_id>/` then lands at `features/<schema_id>/`, where `open_store` looks.
    *   Location: item 39 (`space-push`).
    *   Change: Also upload `data/default/` to the same path in the Space repo, so the Dockerfile's `COPY data/default/ /app/default/` works both locally and on the Space.
    *   Location: step 7a.3 and Verification "Build".
    *   Change: Prefix with "`make default-store` (needs the deploy store locally)". Replace "from a clean checkout" with "from a clean checkout plus `make default-store`".

### [Issue B4] [`egm-design`, `egm-style`, `egm-implementation-readiness`, `egm-codebase-details`, `egm-zoom-out`, `egm-comprehension`] - Severity: Blocker
*   **Affected Scope:** [Lines 76-91](docs/designs/publish_demo.md#L76-L91) (G1), Q6, [940-945](docs/designs/publish_demo.md#L940-L945) (step 5.5), items 7, 27, 42
*   **Discrepancy Description:**
    *   The G1 accuracy rule leaves undefined the seeds, the aggregation, what counts as a hit, and whether the ranking is per area.
    *   The showcase check runs in a default area that has no labels.
    *   The "preset-style classifier" used in 5.5 does not exist yet.
    *   The bench scripts have no `--eval-config`, no P@10 and no store selection.
    *   It is unclear which check decides publishing.
*   **Rationale:** The publish gate cannot be run, and as written a lucky click could pass it.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** The bench harness already seeds queries from labelled objects and samples background from the training side of the eval grid (`eval/bench.py:107-112`). It only lacks P@10, single-object queries and a choice of eval config and store.
*   ***Proposed Edit:***
    *   Location: G1 "Accurate first result" (L81-84).
    *   Change: Two checks, both measured offline on the frozen store (accuracy does not depend on the hardware):
        1.  **One click:** for each of the 4 areas, 20 seeded single-pool queries drawn from `swimming_pool_visible` in that area's test split. Results are ranked within that area's test grid. A hit is a top-10 result that overlaps a `swimming_pool_visible` object. Pass: median P@10 ≥ 0.7 in at least 3 of 4 areas.
        2.  **Showcase:** `make_preset.py` checks at build time that at least 8 of the first 12 gallery cards in the showcase box overlap an FMZK pool. The showcase box therefore has to lie in an area with FMZK labels; Q2 picks it there.
    *   Location: G1 "Recruiter path" (L89-91) and L76.
    *   Change: "The Space is published only when all G1 checks pass: the two accuracy checks (offline, step 5.5 and 7b.1) and the timing checks (on the Space, step 7b.3). The scripted recruiter run is the timing check; it does not judge accuracy."
    *   Location: step 5.5.
    *   Change: Replace "preset-style classifier P@10" with "`bench_classification.py` at n = 2+2 labels (10 seeds, background from the harness's training side), P@10 with the same hit rule". The narrowed criterion is recorded in `docs/imagery_refresh.md` and in G1 itself.
    *   Location: new items in Phase 5.
    *   Change: Add `scripts/bench_retrieval.py`, `scripts/bench_classification.py` and `src/satfinder/eval/bench.py` (Modify):
        *   flags `--eval-config`, `--store <schema_id>`, `--variants pca256_int8`;
        *   P@10 output;
        *   `--n-objects 1`;
        *   `make_harness` takes a store id instead of always picking the newest raw store.
    *   Location: item 42.
    *   Change: Drop the "pinned list of expected boxes" fallback. The e2e run checks only the timings and that the trained finder is used.
    *   Location: Q6.
    *   Change: Align the wording with the new G1.

### [Issue B5] [`egm-implementation-readiness`, `egm-codebase-details`, `egm-style`, `egm-comprehension`] - Severity: Blocker
*   **Affected Scope:** [Lines 821-832](docs/designs/publish_demo.md#L821-L832) (item 3), L270-273, step 5.4
*   **Discrepancy Description:**
    *   There are no numeric saturation or value limits.
    *   "Outline pixels" could mean the boundary ring or the interior.
    *   The output path has no layer, so the two years' runs overwrite each other.
    *   There is no key that matches pools to the builder's polygons, and no CLI.
    *   The input order relative to `eval-data` is not stated.
*   **Rationale:** The pool-visibility label feeds the publish gate, and the script cannot be written from this text.
*   ***AI Suggestion:*** PROPOSE FIX, with one value to confirm
*   ***Justification:*** The brief gives the hue range (155-220°) and the 30 % share, but only "enough saturation and brightness" (`concepts_brief.md:70`). The actual limits are in whatever script produced the 178/400 counts.
*   ***Proposed Edit:***
    *   Location: item 3.
    *   Change: "Input: the raw FMZK cache `<data>/eval/raw/<area>/FMZKGEWOGD.geojson`, filtered to `Schwimmbecken` with the builder's own `polygons()` and indoor-pool rule (`building_overlap`), so it runs before `eval-data`. Pixel set: all pixels inside the polygon (interior, not the ring), at z18. Blue: hue 155-220°, saturation ≥ **S**, value ≥ **V**. Key: the FMZK object id (`OBJECTID`), which the builder also writes into its features (item 6 adds it). Output: `<data>/eval/<layer>/<area>/swimming_pool_visible.geojson` plus `swimming_pool_visible.meta.json` (`layer`, `hue`, `s_min`, `v_min`, `share`, `script_version`). CLI: `mark_visible_pools.py --layer L --areas a b c d`."
    *   Location: §1 step 4 (L270-273).
    *   Change: State the same limits once.
    *   **To confirm:** the S and V values used for the brief's colour check. Give them to me, or I take them from the script that produced the counts if you point me to it.

### [Issue B6] [`egm-codebase-details`] - Severity: Blocker
*   **Affected Scope:** [Lines 981-987](docs/designs/publish_demo.md#L981-L987) (item 16), test 50
*   **Discrepancy Description:** The plan adds "migration to `user_version` 4", but v4 already exists (`db.py:70-73`).
*   **Rationale:** The migration would collide with the existing one.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** Under A4 there are no new session fields, so no migration is needed.
*   ***Proposed Edit:*** Delete item 16. In test 50, delete the migration bullet. In the Phase 6 outcome (L1183), delete "migration v4".

### [Issue A1] [`egm-zoom-out`, `egm-design`, `egm-style`, `egm-implementation-readiness`] - Severity: Major
*   **Affected Scope:** [Lines 303-346](docs/designs/publish_demo.md#L303-L346) (§3), L223-239 (diagram), Q7, L511-519, Alternatives F-H, items 21-25, 30-37, 55, step 7a.3
*   **Discrepancy Description:** The default store, the loader, the swap, the `Phase` enum and the cache clearing are all built before Q7 is measured. A blocking load behind a loading page is never weighed. The swap also causes several findings of its own: loader contention, overlays in flight, and the swap wait.
*   **Rationale:** This is the largest online component, and one measurement decides whether it is needed.
*   ***AI Suggestion:*** PROPOSE FIX (author decision: yes)
*   ***Justification:*** —
*   ***Proposed Edit:***
    *   Location: §3 heading and body.
    *   Change: Retitle to "Startup: decided by the Q7 trial". New first paragraph:

        > Step 7a.3 runs the current app on a private Space with a blocking start: `snapshot_download` of the deploy store, preload, then serve. It measures wake-up to first search answered. **If that is ≤ 60 s (p50 over 5 cold starts), the Space uses the blocking start**: the page shows "Waking up… (n %)" from `/api/health` until the store is ready, and there is no default store, no loader thread and no swap. **Otherwise it uses the default store and one swap**, as described below.

      Keep the swap description as "Option 2". Remove from it:
        *   the preset retrain at the swap (A5: presets retrain once after the swap, like visitor classes, see A5 edit);
        *   the heat-tile cache clearing (registered queries keep their own store; Stage 8 F2).
    *   Location: `Phase`.
    *   Change: `starting | ready | degraded` for option 1; `default | loading | full | degraded` for option 2.
    *   Location: new Alternative under "Hosting and startup".
    *   Change: "**Blocking load behind a loading page.** Pros: no second store, no swap, no stale overlays. Cons: the visitor waits the full download and preload. Chosen if the Q7 trial shows ≤ 60 s."
    *   Location: items 21-25, 34, 37, 55.
    *   Change: Mark the swap-only parts "(option 2 only)": `StoreHolder.swap`, the Loader swap, `make_default_store.py`, `.dockerignore !data/default/`, and the swap tests in test 55.
    *   Location: item 25.
    *   Change: Delete `clear()` and the store version in query ids. New text: "a query registered before the swap keeps scoring its own store; the viewer re-registers on 'All of Vienna loaded'."
    *   Location: Technical risks.
    *   Change: Add "If the swap is used, the loader competes with searches for the 2 cores for about one minute. Measured with `bench_discover.py --url` during `loading`; if p95 misses, the loader thread runs at lower OS priority (`os.nice`)."
    *   Location: Q7 and the phase plan.
    *   Change: "Q7 decides §3 at the end of step 7a.3."

### [Issue A2] [`egm-zoom-out`, `egm-design`, `egm-style`, `egm-comprehension`, `egm-codebase-details`] - Severity: Major
*   **Affected Scope:** [Lines 100-106](docs/designs/publish_demo.md#L100-L106) (G4), [414-453](docs/designs/publish_demo.md#L414-L453) (Stage 2), L262-267, Alternatives I, J, M, L769, items 14, 17, 19, 20, 24, 28, 34, tests 51, 53, 55, 56, 58
*   **Discrepancy Description:**
    *   The client-side `model` cache saves a 0.2-0.5 s retrain, and the server already caches classifiers (`api.py:117-143`). The cache adds a trust boundary with forgeable hashes, four keys, `fit_id` and `block_set_id`, a return-type change, and tests that do not match the code.
    *   G4 contradicts Alternatives I and M, and Alternative J is labelled rejected but was adopted.
    *   L265 wrongly says a refit gives a new store id.
*   **Rationale:** The cost is high and the user sees no benefit.
*   ***AI Suggestion:*** PROPOSE FIX (author decision: drop)
*   ***Justification:*** The schema id does not include the fit (`schema.py:81-89`). The freeze is therefore protected by the Dataset revision pin plus the existing fit-provenance refusal (`compress.py:126-127`), not by the schema id.
*   ***Proposed Edit:***
    *   Location: G4.
    *   Change: "in two stages: first one active class plus read-only presets; then several named classes. Both stages are required before publishing. A class is its labels; the server retrains it on load (0.2-0.5 s) and caches the classifier in memory per label set." Delete the "saved weights are a cache" sentence.
    *   Location: §6 Stage 2.
    *   Change: Retitle to "Stage 2: several named classes". Delete the "Cached weights", "When the cache is used", "The cache equals a retrain" and "Before and after the swap" bullets. Keep "Class list".
    *   Location: §1 step 3 (L262-267).
    *   Change: "From here on the deploy store and its codec fit are fixed. The schema id does not change with a refit, so the freeze is held by two things: the Dataset revision pinned in `deploy.yaml`, and the `fit` provenance check in `compress_store.py`, which refuses to reuse a store fitted differently. A refit means a new Dataset revision and redoing everything after the freeze."
    *   Location: Alternatives I, J, M.
    *   Change:
        *   **I:** delete "and moves the saved-weights work (G4 stage 2) into the publish path".
        *   **J:** retitle to "Labels as the source, weights as a cache (presets and classes)". Reason: "Rejected: a retrain takes 0.2-0.5 s and the server already caches classifiers per label set; a client-side weight cache would add a trust boundary and a staleness risk for no visible gain."
        *   **M:** replace "and the class list with cached weights follows" with "and the class list follows".
    *   Location: Future Improvements L767-769.
    *   Change: Replace "The stage 2 `model` cache with `fit_id` is a first step toward it" with "It would need a saved-weights format with a fit fingerprint, which this design does not build."
    *   Location: items.
    *   Change:
        *   Delete item 19.
        *   Item 14: drop `ClassModel` and the `model` field.
        *   Item 17: drop `to_model` / `from_model`.
        *   Item 20: `train_logistic` keeps its return type.
        *   Item 24: drop the `model` request field and the `model` / `cached` response fields, and drop `fit_id` from `/api/info`.
        *   Item 28: the class list stores labels only.
        *   Item 34: check byte-identical codec files (see B3).
    *   Location: tests.
    *   Change: Delete test 53's cache cases (keep the file only if other cases remain), the `from_model` case in 51, the `model` cases in 56, and `fit_id` in 55 and 58.

### [Issue A3] [`egm-zoom-out`, `egm-implementation-readiness`, `egm-codebase-details`] - Severity: Major
*   **Affected Scope:** [Lines 348-372](docs/designs/publish_demo.md#L348-L372) (§4), CUJ 2, CUJ 3, §7 L479-487, L520-522, items 18, 20, 21, 24, 28, tests 52, 54, 56
*   **Discrepancy Description:** Cooperative cancellation, the 409 response and the 503 busy protocol are built for occasional visitors. They still cannot interrupt training, and they do not reach `/api/topk`.
*   **Rationale:** This is a lot of protocol for a load case nobody has measured.
*   ***AI Suggestion:*** PROPOSE FIX (author decision: yes)
*   ***Justification:*** The minimal version lives entirely in `SearchGate`, so `scan_store` and `session_service` do not change.
*   ***Proposed Edit:***
    *   Location: §4 bullets 2-3.
    *   Change: Replace with:
        *   **One queued job per tab.** "The viewer sends a `client_id` (random, per tab) and an increasing `seq`. The gate keeps `latest[client_id]`. When a job reaches the front of the queue and a newer `seq` exists for its client, it is skipped and answers `{"superseded": true}`, which the viewer ignores. A job that is already running finishes (at most one round, about 1 s). So the queue holds at most one job per active tab, and no request is refused."
    *   Location: CUJ 2 and CUJ 3.
    *   Change: "a newer label replaces the older search if it has not started". In CUJ 3: "The second search waits behind the first, and the status line shows 'Waiting for another search…'."
    *   Location: §7 "Every label starts a search".
    *   Change: Replace "cancels the running search" with "replaces a search that has not started".
    *   Location: Technical risks, "Cancellation is cooperative".
    *   Change: Replace with "A running search is never interrupted. The worst-case wait for a new click is one round plus one training run (about 1.5 s)."
    *   Location: items.
    *   Change:
        *   Delete item 18 and test 52.
        *   Item 20: drop `should_stop`.
        *   Item 21: `SearchGate.run(client_id, seq, fn)` is an `async` method that awaits `loop.run_in_executor` on a single-thread executor and skips superseded jobs. Drop `Busy`, `max_waiting` and the cancel tokens. Keep `exclusive()` (option 2 only).
        *   Item 24: drop the 503 and 409 responses; add `superseded`.
        *   Item 28: drop the retry logic.
        *   Test 54: replace the Busy and cancel cases with "a superseded queued job is skipped; a running job finishes; different clients never skip each other".
        *   Test 56: drop the 503 and 409 cases.

### [Issue A4] [`egm-zoom-out`, `egm-design`, `egm-codebase-details`, `egm-comprehension`] - Severity: Major
*   **Affected Scope:** [Lines 389-412](docs/designs/publish_demo.md#L389-L412) (§6 format v2), CUJ 4, Alternatives K and L, items 14-16, 23, 24, 28, tests 50, 56, 57
*   **Discrepancy Description:** The plan adds a format bump, a `Geometry` model that overlaps `api.GEOMETRY`, v1 defaults that conflict with the test world, and a `check_compatibility` that both returns and raises. No external sessions exist, and the viewer hard-codes `version: 1`.
*   **Rationale:** This guards against changes that do not exist yet.
*   ***AI Suggestion:*** PROPOSE FIX (author decision: minimal)
*   ***Justification:*** All planned stores share zoom, patch size and block size. The schema id already captures the window and core sizes.
*   ***Proposed Edit:***
    *   Location: §6 heading and the "Format v2" bullet.
    *   Change: Retitle to "Classes and the session rule". Replace the "Format v2" bullet with:

        > **No format change.** Sessions stay at export version 1. A session holds its `zoom`, the `schema_id` it was built on, its labels (boxes in global pixels at that zoom, each with a Like or Not label and optional hit patches) and its `iterations` (stored results of earlier search rounds).

    *   Location: the "Compatibility" bullets.
    *   Change: *Different `zoom`*: refused, with a message naming both zooms. *Same zoom, different `schema_id`*: labels kept, `iterations` cleared, `schema_id` updated, and `reanchored: true`. *Same*: loaded as is.
    *   Location: CUJ 4.
    *   Change: "different geometry (zoom, patch size, block size)" becomes "different zoom".
    *   Location: Alternative L.
    *   Change: "geometry decides" becomes "the zoom decides".
    *   Location: item 14.
    *   Change: Delete it.
    *   Location: item 15.
    *   Change: `check_compatibility(session, schema) -> tuple[Session, Status]`, where `Status = Literal["ok", "reanchored"]`. It raises `SessionMismatchError` on a zoom mismatch and never returns `refused`.
    *   Location: items 16, 23, 24, 28.
    *   Change:
        *   Item 16: delete it (see B6).
        *   Item 23: refuse on zoom.
        *   Item 24: keep `POST /api/sessions/check` (one rule for SQLite and browser sessions), and drop `geometry` from `/api/info`.
        *   Item 28: keep `version: 1` exports.
    *   Location: tests.
    *   Change: Test 50 keeps the `check_compatibility` cases, with zoom instead of geometry. Tests 56 and 57 do the same.

### [Issue A5] [`egm-zoom-out`, `egm-design`] - Severity: Major
*   **Affected Scope:** [Lines 308, 315, 334-341](docs/designs/publish_demo.md#L334-L341), L449-453, L523-525, items 17, 23, 27, tests 51, 57
*   **Discrepancy Description:** Preset negatives come only from the roughly 8 km² default area (`background_blocks = default_blocks`). That area is not representative of the city, and the rule needs its own tests.
*   **Rationale:** The rule exists only to keep presets identical across the swap.
*   ***AI Suggestion:*** PROPOSE FIX (author decision: plain random sampling, no special rule)
*   ***Justification:*** —
*   ***Proposed Edit:***
    *   Location: §3 "Presets stay stable across the swap".
    *   Change: Replace with:

        > **Background negatives.** Presets and visitor classes both use the existing random background sample from the loaded store. With option 2, presets are trained once on the default store at boot and once more after the swap; their results may shift slightly at that point, which is accepted.

    *   Location: Technical risks, "Preset stability rests on `default_blocks`".
    *   Change: Replace with "With option 2, the showcase result can change slightly after the swap. The showcase check (G1) runs on the full store."
    *   Location: items 17, 23, 27.
    *   Change:
        *   Item 17: delete the `background_blocks` bullet.
        *   Item 23: delete `background_blocks = default_blocks`.
        *   Item 27: run the check on the full store, and keep the rule that the showcase box lies inside `default_blocks`.
    *   Location: tests.
    *   Change: Delete the subset-vs-full equality cases in 51 and 57.

### [Issue C2] [`egm-structural`, `egm-design`, `egm-zoom-out`] - Severity: Major
*   **Affected Scope:** [Lines 511-528](docs/designs/publish_demo.md#L511-L528), [730-749](docs/designs/publish_demo.md#L730-L749)
*   **Discrepancy Description:** The risks section has no mitigations and no security notes. `workers=1` is not stated, request sizes have no limits, and the WMTS dependency is missing.
*   **Rationale:** The standard requires mitigations and security implications.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** After A2 and A3 the attack surface is small, so a few lines are enough.
*   ***Proposed Edit:***
    *   Location: "Technical risks".
    *   Change: Move it to an H2 "Risks & Mitigations" after "Alternatives Considered", with one mitigation per entry.
        *   Disk: "measured in 7a.3; fallback is option 1 with z17 or a smaller full area".
        *   Re-anchored labels: "accepted; the page says so".
    *   Location: new entries in that section.
    *   Change:
        *   **Vienna WMTS** availability and terms (plan L222), with the fallback "host a coarse pyramid ourselves".
        *   **Security:** imports are validated by the existing pydantic models; at most 200 labels per session; an `aggregate` box of at most 4 × 4 blocks; request bodies of at most 1 MB; an import list of at most 50 sessions.
        *   **Deploy invariant:** uvicorn runs with `workers=1`, because the gate, the caches and the preloaded store are per process.
    *   Location: the same section.
    *   Change: Cross-reference Q6 and Q7.

### [Issue C3] [`egm-zoom-out`, `egm-design`, `egm-style`] - Severity: Major
*   **Affected Scope:** [Lines 85-86](docs/designs/publish_demo.md#L85-L86), CUJ 3, §4, Alternative S, NFR Performance, Verification L1566-1568
*   **Discrepancy Description:** The p95 target does not say whether it is end to end, or whether it applies under overlapping load or during `loading`. "Tile requests never wait" cannot be measured.
*   **Rationale:** With one worker, the second visitor's end-to-end latency is about 2 s, so the gate could pass only by measuring the wrong number.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** —
*   ***Proposed Edit:***
    *   Location: G1 "Search time" and "Map".
    *   Change:
        *   **Search time:** "p95 of one search round, measured end to end at the client, below 1.5 s with one visitor; below 3 s for each of two overlapping visitors; both also during `loading` if option 2 is used."
        *   **Map:** "overlay-tile p95 while a search runs is at most 100 ms above the idle tile p95. Base-map tiles come straight from the Vienna WMTS and are not measured."
    *   Location: Alternative S.
    *   Change: "the p95 target of 1.5 s fails" becomes "the single-visitor p95 rises to 2.3 s as soon as two searches overlap (`docs/compression_benchmark.md:142`)".
    *   Location: NFR Performance and Verification.
    *   Change: Use the same numbers.

### [Issue C4] [`egm-structural`, `egm-style`, `egm-comprehension`] - Severity: Major
*   **Affected Scope:** "decision A/B" (L303, 334, 400, 441, 452, 526); "codec", "centre"/"centring"; session fields; "variant", "prototype", `/api/compare`; "global px", `blocks_px`, the dashed area; `/review-core`
*   **Discrepancy Description:** These terms are used but never defined. "Decision A/B" clashes with Alternatives A and B, and the labels are not defined in the brief either.
*   **Rationale:** A new reader cannot follow the design without these definitions.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** This is a comprehension gap, so it is fixed and not contested.
*   ***Proposed Edit:***
    *   Location: "decision A" and "decision B".
    *   Change: Delete the "(decision A)" and "(decision B)" labels. Where the text relies on them, write the rule itself: "presets are label files" and "labels survive rebuilds".
    *   Location: new "Terms" list at the end of the Overview.
    *   Change:
        *   **store:** precomputed embeddings in 8×8-tile blocks, named by schema id.
        *   **centre:** a mean embedding subtracted before comparison.
        *   **codec:** PCA to 256 dimensions plus int8 quantisation (`pca256_int8`), fitted on a sample of patches.
        *   **quick match:** cosine similarity to the clicked patches; formerly called "prototype".
        *   **trained finder:** logistic regression on the labels plus random background patches.
        *   **variant:** one loaded store in the app.
        *   **global px:** pixel coordinates at the store's zoom.
        *   **`/review-core`:** the AGENTS.md core-logic review step.

### [Issue C5] [`egm-style`, `egm-structural`, `egm-comprehension`] - Severity: Major
*   **Affected Scope:** [L120](docs/designs/publish_demo.md#L120), L663 vs L562; Alternative T L719-726; L49-51, L146; L63-65; L926
*   **Discrepancy Description:**
    *   The basemap.at stamp is called both 2024 and 2025.
    *   Alternative T is "Not rejected".
    *   The water AP figures have no source.
    *   The container claims are presented as checked, but no check is shown.
    *   L926 says "the new `codec:` key, as today".
*   **Rationale:** These contradictions undermine trust in the rest of the document.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** The brief explains the stamp: Graz basemap.at tiles carry "2024" (`concepts_brief.md:60`), and the Vienna basemap.at layer is the 2025 flight with a "2025" stamp (`concepts_brief.md:225`). So the two years are not a contradiction, only unclear wording. The AP figures are from `docs/compression_benchmark.md:103` (intake gap). The `--group app` gap was confirmed in the code by `egm-codebase-details`.
*   ***Proposed Edit:***
    *   L120 and L663: "masking of the '2024' stamp in Graz basemap.at tiles".
    *   L562: "For Vienna it is the 2025 flight, with '2025' printed into the tiles".
    *   Alternative T: move it to Open Questions as "**Q5. Merge or archive v1?** Decided in Phase 8 with the G6 criteria."
    *   L49-51: append "(pilot area, `docs/compression_benchmark.md`; water AP across the four areas runs 0.23-0.82, brief §1)".
    *   L63-65: replace the parenthesis with "(checked: `pyproject.toml` has no `app` group; `app.py:17-43` picks the newest store directory and never reads `deploy.yaml`)".
    *   L926: "read from the existing `codec:` key".

### [Issue C6] [`egm-style`] - Severity: Major
*   **Affected Scope:** [L87](docs/designs/publish_demo.md#L87), L96, L734
*   **Discrepancy Description:** "Usable within 60 s" and "a first screen a non-expert understands without reading" cannot be measured.
*   **Rationale:** G1 is a gate, so its criteria must be measurable.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** —
*   ***Proposed Edit:*** L87: "**Cold start:** within 60 s of a wake-up the first search is answered (option 1: phase `ready`; option 2: phase `default`), and with option 2 the full city is ready within 5 min." L96: "**G3. A first screen with:**". L734: use the same wording.

### [Issue C7] [`egm-structural`, `egm-style`] - Severity: Major
*   **Affected Scope:** [L753](docs/designs/publish_demo.md#L753), L765; Q numbering; Alternative S2; Stage 1/2 headings; L226-237 vs L321, L376; L715-716
*   **Discrepancy Description:**
    *   Additional Resources and Future Improvements sit under the NFR section.
    *   The open questions are numbered Q1, Q2, Q6, Q7.
    *   "Alternative S2" breaks the lettering.
    *   The Stage 1 and Stage 2 headings do not match.
    *   Script and preset paths differ between the diagram and the prose.
    *   Alternative S2's rejection depends on the Verification Plan.
*   **Rationale:** The heading hierarchy and the labels confuse readers.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** —
*   ***Proposed Edit:***
    *   Promote both H3s to H2.
    *   Renumber the open questions Q1-Q4 (Q6 becomes Q3, Q7 becomes Q4, and the new v1 question from C5 becomes Q5), and update every reference. If Q3-Q5 refer to questions that were settled while drafting, tell me and I will add a one-line note instead.
    *   Rename S2 to "Alternative U".
    *   Use matching "**Stage 1: one active class.**" and "**Stage 2: several named classes.**" headings.
    *   Write `configs/presets/<name>.json` and `make_default_store.py` in both places.
    *   Restate the S2/U check inline: "search p95 with a 50-tile burst stays within the G1 Map bound".

### [Issue C8] [`egm-implementation-readiness`, `egm-codebase-details`] - Severity: Major
*   **Affected Scope:** Phase 5 items 1-13
*   **Discrepancy Description:**
    *   The Phase 5 build steps have no stated order.
    *   The raw store is chosen by file age.
    *   The eval filter cannot be enforced as written.
    *   The new `layer:` key clashes with `CategorySpec.layer` (`datasets.py:193`).
    *   `default_eval_path` is in the wrong file.
    *   `tests/test_smoke.py:31-32` breaks once the new region files are added.
    *   The new provenance key invalidates the existing lb2024 store.
*   **Rationale:** Each of these makes an implementer guess.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** These are code facts the reviewer checked, and the ones I checked (Makefile, bench) hold.
*   ***Proposed Edit:***
    *   Step 5.1: add the commands in order (`make data`, `make extract`, `fit_center.py`, eval-data on the pilot) per layer.
    *   Items 10-12: add `--raw <schema_id>` to pin the raw store.
    *   Item 5: rename the top-level key to `imagery_layer:`.
    *   Item 6: name the file that defines `default_eval_path` and list its callers. (I will look these up when applying.)
    *   Test 62: also relax `tests/test_smoke.py:31-32` to allow the summer layers.
    *   Item 12: record the excluded areas in a separate `fit["excluded_areas"]` key, inside `fit_provenance`. Say that this key invalidates the existing `lb2024` deploy store, so the store is either refitted or the key is optional when compared.
    *   Fix the placeholder spellings.

### [Issue C9] [`egm-implementation-readiness`, `egm-codebase-details`] - Severity: Major
*   **Affected Scope:** items 20-33, tests 50-62
*   **Discrepancy Description:**
    *   The result-cache key leaves out the variant.
    *   The `create_app` signature leaves its callers unaddressed.
    *   The `app.py` startup behaviour is not tested.
    *   `make serve` overrides the `deploy.yaml` region.
    *   The test plan has gaps for new logic.
*   **Rationale:** Each of these makes an implementer guess.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** After A2 and A3, several of these items disappear.
*   ***Proposed Edit:***
    *   Drop the result LRU (Stage 5 N1). The classifier cache already covers repeated labels.
    *   Item 24: list every `create_app` caller, and keep the old keyword arguments as a thin adapter for tests.
    *   Item 32: add a test for `app.py` with `SATFINDER_NO_DOWNLOAD=1`.
    *   Item 39: `serve` passes `--region` only when `REGION` is set (`REGION ?=` becomes empty by default).
    *   Add the missing test cases that remain after A1-A4.

### [Issue C10] [`egm-implementation-readiness`] - Severity: Major
*   **Affected Scope:** item 48 [L1396-1408](docs/designs/publish_demo.md#L1396-L1408), the Phase 6 outcome
*   **Discrepancy Description:** `.pi/review/core.md` gets its new rows only in Phase 8, after the core files have already changed.
*   **Rationale:** AGENTS.md requires `/review-core` for these files, and the manifest would not list them in time.
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** —
*   ***Proposed Edit:*** Move item 48 to the start of Phase 5 (eval and bench rows) and Phase 6 (session rule and gate rows). Drop the rows that A2 and A3 removed (class cache, cancellation).

### [Issue D1-D2] [`egm-style`, `egm-comprehension`] - Severity: Nit
*   **Affected Scope:** the wording nits from Stage 7 (N-06, N-11 to N-22) and Stage 9 (N13-N23)
*   **Discrepancy Description:** Wording that is vague, subjective or ungrammatical.
*   **Rationale:** —
*   ***AI Suggestion:*** PROPOSE FIX
*   ***Justification:*** These are cheap to fix while the sections are being rewritten anyway.
*   ***Proposed Edit:**
    *   "2 Like and 2 Not labels"; "p50 0.7-1.1 s, p95 1.0-1.2 s".
    *   "planned to ship"; cite `docs/compression_benchmark.md:142` for 2.3 s.
    *   Remove "most intuitive", "shows off", "costs nothing", "a strong story".
    *   Mark "~50 MB, <1 s" and "milliseconds" as estimates.
    *   "an 'Export all'"; "has tests".
    *   Define "synthetic world" as `tests/app/world.py`.
    *   Rename the "recruiter scenario" test to "first-minute scenario".
    *   One wording for the recruiter path: open → showcase → click → label → train.

### [Issue D3] [`egm-zoom-out`] - Severity: Nit
*   **Affected Scope:** §3-§7 constants
*   **Discrepancy Description:** Implementation constants appear in the architecture sections.
*   **Rationale:** —
*   ***AI Suggestion:*** DECLINE
*   ***Justification:*** A1-A4 already remove most of these constants. The rest (backoff, debounce) are useful to a reader of the architecture.
*   ***Proposed Edit:*** none

### [Issue D4] [`egm-zoom-out`, `egm-codebase-details`] - Severity: Nit
*   **Affected Scope:** generic eval filter (item 4), plan housekeeping (items 46-47), skills cited in items 7, 13, 40
*   **Discrepancy Description:** Small over-build, and skills that do not exist.
*   **Rationale:** —
*   ***AI Suggestion:*** DECLINE
*   ***Justification:** The filter is small and the reviewer said to keep it. The housekeeping is the author's choice. Item 40 is already conditional. I only remove "(notebook template from the `notebooks` skill)" and "(follow the `makefile` skill)", which point to skills that are not in this repo. That is part of D1-D2.
*   ***Proposed Edit:*** none

### [Issue D5] [`egm-codebase-details`] - Severity: Nit
*   **Affected Scope:** items 29, 36, 61
*   **Discrepancy Description:**
    *   Only `huggingface-hub` is a new dependency.
    *   The Dockerfile already sets `SATFINDER_DATA_DIR`.
    *   `huggingface_hub` already passes the import guard.
*   **Rationale:** —
*   ***AI Suggestion:*** DECLINE
*   ***Justification:*** The plan text is not wrong, only redundant.
*   ***Proposed Edit:*** none

### [Issue D6] [`egm-codebase-details`] - Severity: Nit
*   **Affected Scope:** items 22, 24
*   **Discrepancy Description:** There is a circular import risk between `api.py` and `runtime.py`, and some small parameters are unstated.
*   **Rationale:** —
*   ***AI Suggestion:*** DECLINE
*   ***Justification:*** The implementer resolves this while coding by moving `Variant` to its own module. It does not change the design.
*   ***Proposed Edit:*** none

---

## Round 2 resolution (2026-11-06)

**Status: resolved.** Applied to `docs/designs/publish_demo.md` after the final re-audit (`critic_report_r2.md`, `implementation_readiness_report_r2.md`). The implementation plan was rewritten and renumbered to items 1-50.

**Fixed:**
- Readiness Blockers B1-B4:
  - exact default-store file names, including the suffix-less `data` payload;
  - `pool_visibility.geojson`;
  - the existing `--variants`, `--n-objects`, `--ns` and `--source` flags;
  - `session_service.discover(scorer=)` and a separate preset classifier map.
- Readiness Majors M1-M6 and M13:
  - the holder owns phase, progress and variants;
  - the health body keeps `status`;
  - an adapted e2e scenario in Phase 6;
  - the bench and e2e `--url` tools moved into 7a;
  - steps 7a.1 and 7a.2 added, with an explicit option-2 selector;
  - the pool gate defined on train-split seeds, NMS candidates and the median per area;
  - the Dataset is public throughout.
- Also fixed while rewriting: M8-M12, M14-M28 and most Nits.
- Critic Majors 1-7:
  - the 2.3 s citation is restated;
  - the overlay is capped at k ≤ 2, and the preset and heatmap endpoints are gated;
  - the cold-start clock and statistic (5 of 5 runs, 50 s for the option choice), plus a switch to option 2 at 7b.3;
  - the option-2 showcase is checked on both stores, with a containment rule;
  - the unbounded queue is named as an accepted risk;
  - the seed is excluded by the split;
  - the Q3 fallback is written into G1.
- Round-1 items M-04 (loading recorded, not gated), M-06 (`pca128_int8` fallback), N-07, N-12 and N-17 are closed.

**Accepted and deferred:** see "Deferred review items" at the end of the design doc.

**Reviewer claim corrected:** the harness already draws seeds from the train split and ranks the test grid (`harness.py:44-56`, `bench_retrieval.py:60`). G1 now matches the harness, which removes the self-match.

The re-audit cap is reached for Stages 7 and 9, so there is no further review round.
