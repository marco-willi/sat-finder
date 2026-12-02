# sat-finder v2: Finish and Publish the Demo

* **Author:** Marco Willi
* **Date:** 2026-11-05

## Overview

The goal is to finish sat-finder v2 as a public, free Hugging Face Space. The target visitor is a recruiter who tries it for about a minute and should come away with "this works, and it is impressive".

The demo shows four things:

1. **One-click search.** Click an object (for example a pool) and the best matches across the city are correct. Scores come from cosine similarity over precomputed DINOv3-SAT patch embeddings. No neural network runs on the server.
2. **Speed.** Panning and zooming the map never lags. The similarity overlay may take a moment; today one search round over all of Vienna takes 0.7–1 s on 2 cores.
3. **Classes you can train and keep.** Name a class, mark examples with "like this" or "not this", train a small classifier on the embeddings, and save it.
Transfer between cities (a class trained in Graz applied to Vienna) was part of the first concept. It is **dropped for now** (decided 2026-11-05) because the review found it needs a shared codec, saved weights, Graz extraction and stamp masking; sections 2 and 3 keep the findings for later.

Supporting work:
- Vienna imagery moves from the early-spring 2024 flight to a summer flight (`lb2022` or `lb2023`, chosen after a pilot build), so pools are visible.
- A README write-up reports the results, including the negative result for positional debiasing.
- Afterwards, decide whether v2 replaces v1 (`marco-willi/sat-finder`).

v1 searches one 5.9k × 7.2k px crop. v2's main step up is that it searches the whole city and learns from feedback.

## Analysis

Six review lenses examined the concept: design, codebase details, scope, comprehension by a newcomer, implementation readiness, and plan structure. The findings below are ordered by severity. Claims about the code were checked against the repository.

### 1. The first minute can be lost before anything works (blocker)

A free Space sleeps when idle, so a recruiter will often be the one who wakes it. A wake-up means:
- the container boots;
- the full Vienna store (2.8 GB) is downloaded again, because the free Space disk does not survive restarts;
- the store is preloaded into memory (35–44 s measured locally; not measured on Space hardware).

After that the viewer opens on a blank map next to a panel of tuning controls, and a click outside the dashed area returns a red error. The first click also uses the weakest method. A single click scores by plain similarity, which on water reached an average precision (AP) of 0.21, or 0.32 with centring, against 0.81 for the classifier at 20 labels. Results also vary a lot between areas of Vienna: water AP runs from 0.23 to 0.82.

**Proposed response:**
- **A small default area inside the Docker image.** It is tens of MB, so it is usable within seconds. The rest of Vienna downloads in the background from an HF Dataset pinned to a fixed revision.
- **A one-button showcase**, e.g. "Try it: find pools". It flies to a known pool, runs a search with a pre-trained starter class, and shows the count and time ("312 similar spots, 0.8 s"). The first thing a visitor sees then reflects the classifier, not the weakest path.
- **Choose the default area partly for how well it shows off**, and say so openly in the README.
- **The first measurement on real hardware is wake-up to first result**, with a target number (see section 9).

### 2. Graz-to-Vienna transfer cannot work as the code stands (deferred: transfer dropped for now)

The code checks found five gaps:
- A saved session holds only the label boxes. Classifier weights are never saved; they are rebuilt from the labels each time.
- The compression step (PCA to 256 dimensions plus int8) is fitted per store. Weights trained on a Graz store mean nothing on a Vienna store.
- The store's schema id includes the imagery layer, so the app refuses to mix Graz and Vienna stores by design.
- No Graz store has been extracted yet.
- The app and viewer accept a single basemap URL, so there is no region switch.

**Proposed response:**
- **One shared feature space.** Encode Graz with the frozen Vienna centre and PCA. Training in the raw 1024-d space and folding the PCA into the weights is an alternative.
- **A saved-classifier format:** weights, bias, codec fit id, centre hash, source region and label counts.
- **A compatibility rule** that allows a different imagery layer while requiring the same model, zoom and codec fit.
- **A region selector** in the API and viewer.
- **Optional:** re-centre each region on its own mean, as a cheap form of adaptation. Measure it before relying on it.

### 3. The year stamp in Graz imagery will mislead a Graz classifier (deferred with transfer)

basemap.at tiles carry "2024" printed into the image at repeating positions. A classifier trained on Graz can learn "contains the stamp" as a feature. Transfer to Vienna would then fail for the wrong reason, or match stamp-like text.

**Proposed response:**
- **Detect and mask stamp patches** as its own step. Exclude them from training, background sampling and scoring.
- **Add a test** that a query built from stamp patches alone finds nothing in Vienna.
- **Check first** whether another basemap.at zoom level or layer has no stamp.

### 4. Switching to a summer flight reruns the whole pipeline (blocker / major)

**Evidence for the switch (measured 2026-11-05).** We took a seeded random sample of 100 FMZK-labelled pools per evaluation area (400 in total). A pool counts as "visible" when at least 30 % of its outline is pool-blue (hue about 155–220°, enough saturation and brightness) in the z18 tiles:

| area | lb2022 | lb2023 | lb2024 (current) | lb (2025, not year-pinned) |
|---|---|---|---|---|
| pilot | 26/100 | 31/100 | 11/100 | 15/100 |
| donaustadt | 43/100 | 41/100 | 19/100 | 22/100 |
| favoriten | 52/100 | 52/100 | 21/100 | 26/100 |
| penzing | 57/100 | 42/100 | 20/100 | 27/100 |
| **all** | **178/400** | **166/400** | **71/400** | **90/400** |
| all, at ≥ 50 % blue | 146/400 | 105/400 | 42/400 | 61/400 |

What the numbers show:
- Both summer flights show 2.3–2.5× as many visible pools as `lb2024`.
- `lb2022` is ahead of `lb2023`, clearly at the stricter threshold. `lb2023` images look darker, with longer shadows.
- The 2025 flight is weak despite its summer look.
- Even in the best year, only about 45 % of labelled pools look like water. The rest are covered, under trees or empty, so the eval labels still need a "visible" filter.

Limits of this check:
- A fixed colour threshold is a rough proxy.
- Label outlines may be slightly offset from the image.
- The visual contact sheet (16 pools × 4 layers) was too small to judge single pools.

The year is therefore **not fixed yet**: the pilot step below builds both summer years.

The original spot check behind "`lb2023`" was only two locations judged by eye.

The plan currently pins `lb2024` (decision 11), and every reported number was measured on the spring imagery:
- the codec choice;
- the AP tables;
- the debiasing result;
- the per-area evaluation.

The layer is hardcoded in several places: the schema default (`schema.py:35`), the region configs, a smoke test, the attribution text and the README. Pools are excluded from evaluation in `configs/eval/vienna.yaml`. `app.py` serves whichever store directory is newest and never reads `configs/deploy.yaml`, so a rebuild could change what the demo serves without anyone choosing it.

**Proposed response:**
- **A new decision** that the chosen summer layer replaces decision 11.
- **Pilot first, both years:** rebuild only the pilot area (about 2.5k tiles each) in `lb2022` and `lb2023`. Inspect pools and other candidate examples by eye, run one-click retrieval on both, then pick the year before rebuilding all of Vienna.
- **A fixed order with a freeze point:** download → extract → fit centre → fit codec outside all four test areas → **freeze the codec** → compress → rebuild eval → benchmarks → README → deploy. Fitting outside all test areas also fixes the leakage caveat from step 4.1. Saved classes and the Graz store depend on the frozen codec, so they come after it.
- **New config files** for the new layer instead of editing the old ones. Keep the `lb2024` stores if disk allows; the raw store is 23 GB.
- **Pin the served store and region in `deploy.yaml`**, have the app read it, and check at startup that the store's layer matches the basemap layer.
- **A pool-visibility gate.** Mark which labelled pools are visible in the chosen year, in a versioned label file; the colour test above is a starting point. If one-click retrieval on visible pools misses the accuracy target in section 9, pick a different lead example.
- **Red cars have no ground truth.** At about 11 px a car is smaller than one 16 px patch, so measure before making them the lead example.

### 5. The demo container does not build today (blocker)

- The Dockerfile installs `uv sync --group app`, but `pyproject.toml` has no `app` group, so the build fails.
- `huggingface-hub` is only in the offline group.
- There is no code that downloads the data at startup.

**Proposed response:**
- **Fix the dependency group.**
- **Add a startup download** that fetches the default area first and the rest in the background. If the download fails, retry, then fall back to the default area.
- **Report download and preload timings** in a health endpoint.
- **Make "docker build and run from a clean checkout" the first step** of the Space work.

### 6. Two visitors at once can slow everyone (major)

The API runs compute in a shared thread pool. A search running alongside a burst of overlay-tile requests, or a second visitor, makes the numeric library compete for the 2 cores; one such case was measured at 2.3 s instead of about 1 s.

**Proposed response:**
- **One lock around city-wide searches**, and a separate small pool for overlay tiles, so map tiles are never blocked.
- **A new click cancels the old search.**
- **Cache results by label set.**
- **When busy, answer "busy, retry"** and show a small queue indicator in the UI.

The custom OpenSeadragon + FastAPI viewer stays; going back to Gradio is not proposed. AGENTS.md still describes Gradio and should be updated.

### 7. The multi-class workspace is larger than a one-minute visit needs (major)

A recruiter will use one class at most. Some pieces already exist:
- sessions saved in the browser, with export and import;
- the automatic switch to the classifier;
- a comparison endpoint.

Missing are grouping several classes, saved weights, and refusing sessions from a different store (today the app only warns).

**Proposed response:**
- **Build in two stages.** First, one active class plus a few read-only preset classes, which the showcase button needs anyway. Second, a full class list with save and switch.
- **Version the session format** (bump the schema version), with an import path from the old format and a round-trip test.
- **Store boxes as map coordinates** so a class survives a store rebuild.
- **Say plainly that "saved" means "saved in this browser".**

### 8. A non-expert must understand the screen without reading (major)

- **Plain labels:** "Like this / Not this" instead of positive/negative, "Find similar" instead of "Find candidates", "Quick match" and "Trained finder" instead of prototype and classifier. Add a legend for the overlay and hide raw numbers such as "0.83 · 12p".
- **Fewer controls on screen:** tuning controls go under "Advanced". An out-of-area click shows a gentle hint, not an error.
- **Phones:** Shift-click and Alt-drag do not exist there. Add a visible Yes/No toggle, or state "desktop only".
- **Click flow:** decide whether a click starts a search on its own. If it does, show the gallery first and fill in the overlay afterwards.
- **Weak transfer, shown honestly:** a labelled side-by-side card, e.g. "Graz-trained: 5/20 pools; Vienna-trained: 16/20". Add one line on why (different flight, season, camera, stamp) and a next step ("add 3 Vienna examples to adapt it").

### 9. "Works and impresses" needs numbers (major)

Proposed acceptance criteria:
- **Accurate:** after one click on a pool, at least 7 of the top 10 results are pools in at least 3 of the 4 evaluation areas, or at least 8 of the first 12 gallery cards are correct for the showcase.
- **Search time:** p95 of a search round under 1.5 s on real CPU Basic.
- **Map:** tile requests never wait on the backend.
- **Cold start:** usable default area in under 60 s; full city in under 5 min.
- **Recruiter path:** a scripted run (open → click → results → label → train) finishes in under 60 s. This run is the pass/fail check for publishing.
- **Transfer:** Graz-trained against Vienna-trained at the same number of labels, on the Vienna evaluation areas, shown in the UI and the README.

### 10. The plan document, README and v1 decision (major / minor)

**The plan needs restructuring.** The current Phase 5 ships v1's small regions instead of all of Vienna, which conflicts with this concept. Proposed phases:
- **5 – Imagery refresh** (summer flight, `lb2022` or `lb2023`): ends in a milestone with the codec frozen and the pool gate passed.
- **6 – Class workspace:** can start now on the current data.
- **7 – Space:** 7.1 is an infrastructure trial on the current `lb2024` data and can start now; the last step is the public-demo milestone.
- *(Graz transfer: dropped for now; a later phase if revived.)*
- **8 – README and the v1 decision.** This absorbs 4.4; 4.2 and 4.3 become inputs only where the README needs them.

The plan file also needs a cleanup:
- move about 165 lines of history to a separate file;
- fix the status line that contradicts the progress list;
- sort the decision numbering.

**README, for a two-minute technical read:**
- the pitch, the Space link and a short GIF of the showcase;
- a diagram that splits offline GPU work from online CPU work;
- a results table: centring gain, compression trade-off, quick match against classifier (with the note that they were compared on unequal labels), and the per-area spread;
- a "what did not work" section on positional debiasing (AP change ≤ 0.005; position explains 1.24 % of the variance);
- known limits;
- one command per reported number, each tagged with its store and imagery layer.

**v1:**
- **Merge criteria:** v2 matches or beats v1 on v1's own regions and covers every v1 feature listed in `docs/migration.md`.
- **Process:** tag `v1-final`, keep the v1 Space running until v2 is verified on real hardware, and keep the URL that recruiters see stable.
- **Simpler alternative:** archive v1 with a pointer to v2 instead of merging the histories.

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * A public free HF Space (CPU Basic) that passes the acceptance criteria in section 9.
  * A small default area in the container image, a one-button showcase with pre-trained presets, and the rest of Vienna loading in the background.
  * Vienna rebuilt on a summer flight (`lb2022` or `lb2023`, chosen after a pilot build of both), with a frozen codec fitted outside all test areas.
  * A class workspace: one active class plus presets first, then several named classes with saved weights. Sessions stay in the browser, with export and import.
  * Plain-language UI, a lock and cancellation for concurrent searches, and a deploy configuration the app actually reads.
  * A README with results (centring, compression, quick match vs classifier, debiasing negative result) and reproducible commands.
  * A merge-or-archive decision for v1, with explicit criteria.
* **Out-of-Scope Non-Goals:**
  * Graz, and transfer of classes between cities (dropped for now; sections 2 and 3 list what it would need).
  * Paid Space hardware or persistent storage.
  * Positional debiasing in the demo (measured: no gain).
  * A switch between compression methods in the demo; only `pca256_int8` ships.
  * Stride-8 extraction and higher-resolution inference (deferred steps 3.3 and 3.4).
  * The full evaluation grid (retriever × variant × codec × selection), except what the README needs.
  * A blog post (possible later).
  * Neural-network inference on the Space.

## Alternatives Weighed

- **Keep `lb2024` (spring) imagery.** Rejected by author: pools are mostly covered, so the most intuitive example fails.
- **Use the `lb` layer (currently 2025, summer).** Rejected for two reasons. The layer is not tied to a year, so when the city publishes 2026 the streamed map and the stored features would show different images. It also showed only 90/400 visible pools in the colour test, against 166–178 for 2022/2023.
- **Graz → Vienna transfer.** Dropped by author for now. It needs a shared codec, a saved-classifier format, a full Graz extraction and masking of the year stamp.
- **Use `lb2019` or `lb2020` (summer).** Rejected: the "ViennaGIS" watermark is printed into the image.
- **basemap.at for Vienna.** Rejected: it is the 2025 flight with a "2025" stamp in the image. For Graz it is the only option found, so the stamp must be masked there.
- **Paid hardware or persistent storage to avoid cold starts.** Rejected by author: out of scope for now. A small default area inside the image is used instead.
- **Positional (INSID3-style) debiasing in the demo.** Rejected by author: AP change ≤ 0.005 in the benchmark, reported in the README only.
- **A codec or variant switch in the demo.** Rejected: compression makes city-wide search possible but is not something a visitor gains from comparing.
- **Return to Gradio for the UI.** Rejected: the custom OpenSeadragon viewer already does the map, gallery and batch review; Gradio would add a layer without adding capability.
- **Fit a separate codec for Graz.** Rejected: weights would not carry across cities. One frozen Vienna codec (or raw-space weights) is required for transfer.
- **Full multi-class workspace first.** Deferred: a one-minute visit uses one class. Presets plus one active class come first.
- **Merge the v1 and v2 git histories.** Open: archiving v1 with a pointer may be simpler; decided in phase 8.

## Key Decisions & Staging for Next Steps

**Decided:**
1. The audience is a recruiter visiting for about a minute. Success means it visibly works and impresses, measured by the criteria in section 9.
2. Hosting is a free CPU Basic Space. Cold start is handled by a small default area in the image, a one-button showcase with pre-trained preset classes (accepted by author), and background loading of the rest.
3. Vienna moves to a summer flight. The pilot area is built in both `lb2022` and `lb2023`, inspected by eye and with one-click retrieval, then one year is chosen. After that come the codec freeze point and the pool-visibility gate. Another lead example (e.g. red cars) is acceptable if pools fail the gate.
4. Graz and cross-city transfer are dropped for now.
5. Debiasing stays out of the demo and goes into the README as a negative result.
6. v2 replaces v1 if v2 works well and v1 offers no advantage. The exact criteria are in section 10.

**Open, to settle in the design draft:**
- `lb2022` or `lb2023`, after the pilot build of both.
- Which default area, and which lead example after the pool gate.
- Whether a click starts a search automatically.
- Whether the app supports phones or states "desktop only".

**Suggested order:**
1. **Now, in parallel:**
   - fix the Docker build and run a Space trial on the current data;
   - start the plain-language UI with one active class and presets;
   - start the pilot builds in `lb2022` and `lb2023`.
2. **Then:** choose the year, rebuild all of Vienna and freeze the codec.
3. **Then:** the public Space, measured against the acceptance criteria.
4. **Last:** the README and the v1 decision.
