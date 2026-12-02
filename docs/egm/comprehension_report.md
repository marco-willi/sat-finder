# Comprehension Report: Stage 6

Target: `/workspace/docs/designs/publish_demo.md`. FeatureRange is lines 1-778 and DetailedRange is lines 779-1577.
Reviewer: `egm-comprehension` (completed). It read only the document, with no standard and no extra context.

## FeatureRange (lines 1-778)

### What this proposes
The design turns sat-finder v2, a local tool that finds objects similar to a clicked example across Vienna aerial photos, into a public demo on a free Hugging Face Space. It has six parts:
- Rebuild the city-wide feature store on a summer flight (lb2022 or lb2023, picked after a pilot build of both) so that pools look like water. The codec and centre are fitted outside the four test areas and then frozen.
- Ship a small default area inside the Docker image. The full 2.8 GB store downloads in the background and replaces it in a single swap.
- Run city-wide searches through one worker with a bounded queue, and let a newer click cancel an older one.
- Simplify the UI, with a one-button showcase built on a preset class.
- Let visitors keep named classes in the browser. Labels are the source of truth, and weights are a checked cache.
- Publish only after a scripted "recruiter path" passes the G1 criteria on the real hardware, then write a README and decide whether v1 is merged or archived.

### How the existing system works, per this document
Each 16 px patch of Vienna orthophotos (layer lb2024, early spring) has a precomputed DINOv3-SAT embedding. The embeddings are stored compressed (pca256_int8, 2.79 GB) in a "store" made of 8x8-tile blocks and identified by a schema id that includes the imagery layer. A search uses cosine similarity ("quick match") or a logistic regression trained on like/not-like labels plus random background patches ("trained finder"), and scans every block. The FastAPI app runs every endpoint in one shared thread pool, serves the newest store directory it finds, and ignores configs/deploy.yaml. The Docker build fails because the `app` dependency group is missing. Sessions (boxes, hit patches, iterations, params) carry a schema id and can be exported. Locally the SQLite store saves them; in the viewer, localStorage keeps an index of them.

## DetailedRange (lines 779-1577)

### What this proposes
The work runs in phases:
- Phase 5 (imagery): new region and eval configs per layer, a pool-visibility script and an eval filter, multi-area exclusion when fitting the centre and codec, then the freeze and the pool gate.
- Phase 6 (classes and UI): session format v2 with geometry and an optional cached `model`, and the compatibility rule (refused / reanchored / ok). It also adds fixed background blocks and a weight cache to the classifier, cancellable scans, and new modules: SearchGate, StoreHolder/Loader/Phase, PresetRegistry. Then the API and viewer changes.
- Phase 7a (container trial on lb2024): fix the dependency group, add a DeployConfig loader, default-store and publish scripts, Dockerfile and Space card changes, and measure the Space limits.
- Phase 7b: choose the default area, build the preset, publish the store, push, and run the G1 gate.
- Phase 8: README, AGENTS.md, plan cleanup, and the v1 decision.
- A test list and a verification plan come last.

### How the existing system works, per this document
The existing system is the same as above, plus these specifics: `scan_store` scans blocks; `LogisticRetriever` and `build_training_set` sample background through `store.sample_patches`; `blocks_outside_test` excludes one eval area; `import_session` reads v1 sessions; SQLite is at user_version 3; `create_app` builds a fixed `variants` dict; `scripts/e2e_ui.py` and `bench_discover.py` exist; and `check_region_layer` already refuses a basemap layer that differs from the store's layer.

The reviewer could paraphrase both sections, so neither section is a Blocker on that basis. The findings below are where the parts do not connect, or where a new reader needs knowledge the document does not give.

## Findings

Summary: 0 🔴 Blocker, 6 🟡 Major, 15 🟢 Nit.

1. 🟡 Major. Lines 244-246, 262-266, 633, 1014-1016 (schema id vs. fit).
   Gap: Line 265 says "A later refit means a new store id". Line 633 says a codec refit invalidates saved classes under a strict rule. Line 1015 says "the schema id does not change with the fit, so a cache key needs its own fit fingerprint".
   Rationale: These cannot all be true. Whether a refit changes the schema id decides two things: whether decision B treats a refit session as `ok` or `reanchored`, and why `fit_id` exists at all. A reader cannot tell whether the freeze guarantee comes from the schema id or from `fit_id`.

2. 🟡 Major. Lines 81-84, 145-150, 940-945 (G1 accuracy criterion).
   Gap: The criterion is "after the showcase search or one click on a pool, at least 7 of the top 10 results are pools in at least 3 of the 4 evaluation areas". It does not say how one showcase search, which runs on a preset in the default area, can produce a top 10 "in" each of four areas. It does not say whether "top 10" means the global ranking or a ranking restricted to each area. It also does not say where the click is made.
   Rationale: G1 is the publish gate, and line 76 says it must pass "on the real hardware". Yet step 5.5 measures it offline with `bench_retrieval.py`, and Q6 says the criterion may be narrowed. A new reader cannot tell what exactly passes or fails, or where it is measured.

3. 🟡 Major. Lines 940-945 vs. 1117-1135 and 1318-1321 (pool gate before the preset exists).
   Gap: Step 5.5 checks a "preset-style classifier P@10", but the only preset (`pools.json`) is labelled and created in step 7b.1, after the gate.
   Rationale: The document never says which labels the gate's classifier uses: how many, from where, or which background blocks. Yet the gate's fallback branch (narrow G1 to the showcase) relies on that classifier passing.

4. 🟡 Major. Lines 303, 334, 400, 441-442, 452, 526, 534 ("decision A" / "decision B").
   Gap: Decisions A and B are never defined. "Decision A" labels both the startup design (section 3 heading) and "presets are label files" (line 334). The letters also clash with "Alternative A" (keep lb2024) and "Alternative B" (`lb` layer).
   Rationale: A reader trying to follow "decision A" lands on an unrelated alternative. These labels presumably come from the concepts brief, which this test does not supply.

5. 🟡 Major. Lines 13, 20, 50, 230-232, 262 and throughout ("codec", "centre"/"centring", `pca256_int8`).
   Gap: "Codec", "codec fit", "centre" and "centring" are used as core concepts but never defined. The reader has to guess that centring subtracts a fitted mean embedding and that the codec is a PCA-to-256-dimensions plus int8 quantiser.
   Rationale: The freeze point, the leakage argument ("fitted outside all four test areas") and `fit_id` all depend on knowing what is being fitted and why fitting on test areas would leak.

6. 🟡 Major. Lines 324, 377, 403, 430, 1127-1132 (session contents: "hit patches", "boxes", "iterations", "params").
   Gap: The session's fields are named but never explained. It is unclear what a hit patch is compared with a box, what the stored `iterations` are, and which params are meant.
   Rationale: Decision B keeps some of these and drops others ("labels, boxes and hit patches are kept, stored iterations are dropped"), and `labels_hash` is computed over them. Without the definitions, a reader cannot judge whether the rule is right.

7. 🟢 Nit. Lines 260-261, 902 ("leakage caveat from step 4.1").
   Gap: The document says the change removes a caveat but never states it.
   Rationale: The reader has to infer that today the fit includes some test areas.

8. 🟢 Nit. Lines 18, 127-130, 774, 759, 1384-1389 (external plan references).
   Gap: "Milestone 2", "steps 3.3 and 3.4", "Phase 4 / 4.2-4.4", "B.8", "decision 11/16" and "Phase 5" all point to PLAN_IMPLEMENTATION.md with no one-line summary.
   Rationale: The file is linked, but a short gloss would make the non-goals readable without opening it.

9. 🟢 Nit. Lines 89-90 vs. 500-501 and 1333-1337 (recruiter path).
   Gap: G1 gives the path as "open → click → results → label → train". Later sections give "open → showcase → click → label → train".
   Rationale: This is the scripted publish check, so its steps should be stated one way.

10. 🟢 Nit. Lines 172-176 vs. 487 and 1336 (CUJ 2, "after the fourth label").
    Gap: The visitor clicks an object and then gives 2 Like and 2 Not, which is five label actions. It is unclear whether the first click counts as a Like and which label triggers the trained finder.

11. 🟢 Nit. Lines 120, 562, 663 (basemap.at stamp year).
    Gap: The stamp is called "2024" in the Non-Goals and in Alternative N, but "2025" in Alternative D.

12. 🟢 Nit. Lines 135-154, 794-799 (open question numbering).
    Gap: Only Q1, Q2, Q6 and Q7 appear. The reader may wonder whether Q3-Q5 were resolved, dropped or left out.

13. 🟢 Nit. Lines 271, 824, 850 ("FMZK `Schwimmbecken`").
    Gap: FMZK, the source of the pool ground truth, is never named or linked. The licensing line 742 only says "Stadt Wien open data".

14. 🟢 Nit. Line 827 (pool-blue thresholds).
    Gap: "Saturation and value above the brief's limits" leaves the visibility rule, which feeds the publish gate, incomplete without the brief.

15. 🟢 Nit. Lines 49, 378, 468-469 ("the dashed area", "global px", `blocks_px`).
    Gap: The loaded-area outline and the pixel coordinate system are used but not introduced.

16. 🟢 Nit. Lines 124, 331-333, 461, 1097, 465 ("variant", "prototype", "selection", "index", "compare view").
    Gap: These terms come from the existing app and are not explained.
    - "Prototype" appears only as the old name of quick match.
    - "Selection" and "index" are part of the result-cache key, and "index" is missing from the Technical Plan's version of that key (line 366).
    - What `/api/compare` does is never said.

17. 🟢 Nit. Lines 354-356, 483 (`/api/heat/query`).
    Gap: Line 355 places classifier training inside `/api/heat/query`, and line 483 says the overlay is "registered" there. It is unclear why an overlay registration call trains a classifier.

18. 🟢 Nit. Lines 289 vs. 1244 (default store directory name).
    Gap: deploy.yaml expects `<schema_id>__default`, but `make_default_store.py` writes to `<out>/<schema_id>/`.

19. 🟢 Nit. Line 926 ("the new `codec:` key, as today").
    Gap: "New" and "as today" contradict each other. Line 1203 also mentions existing `fallback_*` / `raw_reference` keys, and the current contents of deploy.yaml are never described.

20. 🟢 Nit. Lines 784-786, 867, 921, 1295-1300 (`/review-core`, "core:" scope tags, "skills").
    Gap: The agent review workflow and the "skills" convention are referenced but not explained. A short gloss or a link to AGENTS.md would make them understandable.

21. 🟢 Nit. Lines 64-65.
    Gap: Lines 64-65 promise the three container claims are "checked against the code in the Technical Plan". Only the dependency-group claim is visibly confirmed (lines 493, 1195-1196).

## Verdict

The document holds together, and a new reader can follow what is being built and why. Six Major self-containment gaps should be fixed before it is used as a hand-off spec. The most important are:
- the contradiction about whether a refit changes the schema id (finding 1);
- the unclear definition and measurement point of the G1 accuracy gate (finding 2);
- the pool gate depending on a preset that does not exist yet (finding 3);
- the undefined decision A/B labels (finding 4).

No Blockers.
