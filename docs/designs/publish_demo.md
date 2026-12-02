# sat-finder v2: Finish and Publish the Demo

*   **Author:** Marco Willi
*   **Status:** Proposed
*   **Date:** 2026-11-06

--------------------------------------------------------------------------------

## Overview

sat-finder v2 finds structures in Vienna orthophotos. A user clicks an example,
such as a swimming pool, and the app ranks similar places across the whole
city. Each 16 px patch of the imagery has a precomputed DINOv3-SAT embedding.
Search compares those embeddings by cosine similarity. A small logistic
regression is trained on the user's "like this" and "not this" labels. No
neural network runs at serving time.

Locally, the work is done up to Milestone 2 (all of Vienna searchable in the
local app) in
[`.pi/plans/PLAN_IMPLEMENTATION.md`](../../.pi/plans/PLAN_IMPLEMENTATION.md). All of
Vienna is searchable from a 2.79 GB compressed store (`pca256_int8`). One search
round takes p50 0.7–1.1 s and p95 1.0–1.2 s on 2 pinned cores
([`docs/compression_benchmark.md`](../compression_benchmark.md)), and the
trained finder retrains in 0.2–0.5 s.

This design covers the remaining work to turn that local app into a public demo
on a free Hugging Face Space:

1.  Move the Vienna imagery to a summer flight, so pools show as water.
2.  Make the first minute on the Space work for a visitor who does not know the
    tool.
3.  Let a visitor train and keep a named class.
4.  Write a README that reports the results, including what did not work.
5.  Decide whether v2 replaces v1 (`marco-willi/sat-finder`).

Its source is the concepts brief of 2026-11-05
([`concepts_brief.md`](../egm/concepts_brief.md)). It replaces the Phase 5 plan in
`PLAN_IMPLEMENTATION.md`, which planned to ship v1's two small regions instead
of all of Vienna.

**Terms used below.**

*   **Store:** the precomputed embeddings of one imagery layer, split into
    blocks of 8 × 8 map tiles and named by a **schema id**. The schema id hashes
    the feature settings (model, imagery layer, zoom, patch size, codec name),
    not the fitted codec values.
*   **Centre / centring:** a mean embedding, fitted on a sample of patches and
    subtracted before comparison. It raises retrieval quality (water, pilot:
    quick-match AP 0.21 → 0.32).
*   **Codec:** the compression of a raw 1024-dimensional fp16 embedding to 256
    dimensions by PCA plus int8 quantisation (`pca256_int8`). The PCA is fitted
    on a sample of patches. Fitting centre or codec on patches of a test area
    would leak test data into the features.
*   **Quick match:** cosine similarity to the clicked patches (in the code and
    older docs: "prototype").
*   **Trained finder:** the logistic regression on the visitor's labels plus
    random background patches of the store as extra negatives.
*   **Label:** a box in global pixel coordinates (pixels at the store's zoom,
    counted from the map origin) marked Like or Not, optionally with the
    patches inside it that were hit ("hit patches").
*   **Session:** one class: its labels, its search parameters, and its stored
    results of earlier search rounds (`iterations`).
*   **Variant:** one loaded store in the app. Locally several can be loaded side
    by side; the Space serves one.
*   **`/review-core`:** the review step that AGENTS.md requires after changes to
    files listed in `.pi/review/core.md`.

## The Problem

The app works for its author on a local machine with a preloaded store. Four
things stop it from working as a public demo.

**The first minute fails.** A free Space sleeps when idle, so the visitor is
often the one who wakes it. A wake-up boots the container, downloads the 2.8 GB
store again (free Space disk does not survive restarts) and preloads it into
memory. Preloading alone took 35–44 s locally. The visitor then sees a blank map
next to a panel of tuning controls. A click outside the loaded area (shown as a
dashed outline) returns a red error. The first click also uses the weaker
method: on the pilot area, quick match reached a water AP of 0.21 (0.32 with
centring), against 0.81 for the trained finder at 20 labels
([`docs/compression_benchmark.md`](../compression_benchmark.md)).

**The lead example is not in the imagery.** The current layer `lb2024` was
flown in early spring. Most pools are covered or empty. In a colour check on 400
labelled pools, 71 looked like water in `lb2024`, against 178 in `lb2022` and
166 in `lb2023` (brief §4). Switching layers reruns extraction, centring, codec
fitting, evaluation and benchmarks. Every number measured so far is on spring
imagery.

**The container does not build or fetch its data.** The Dockerfile installs a
dependency group `app` that `pyproject.toml` does not define. Nothing downloads
the store at startup. The app serves the newest store directory it finds and
does not read `configs/deploy.yaml`, so a rebuild can change what the demo
serves without anyone choosing it. (Checked: `pyproject.toml` has no `app`
group; `app.py` picks the newest store directory and never reads
`deploy.yaml`.)

**Two visitors at once slow each other down.** Searches and overlay-tile
requests share one thread pool and compete for 2 cores. Two overlapping searches
have not been measured. The closest measurement is in
`docs/compression_benchmark.md` (B.8): splitting one city-wide scan over two
worker threads made it slower, 2.3 s instead of about 1 s, because the two
threads oversubscribe the BLAS cores. Two overlapping searches run two such
scans at once, so the same effect is expected; step 7a.3 measures it.

Without a working demo, the project cannot be shown to the intended audience:
a recruiter who will spend about a minute on it.

## Goals

v2 stays on the Space only when every criterion in G1 passes: the two
accuracy checks offline on the frozen store (steps 5.5 and 7b.1; accuracy does
not depend on the hardware), and the timing checks on the Space itself
(step 7b.3). Since the first trial (2026-11-06) the Space serves v2 on the `lb2024`
store; the author chose to keep it there rather than restore v1 (§8).
G2–G6 are the work needed to get there and to explain the result.

*   **G1. v2 served from the existing public Space `marco-willi/sat-finder`
    (free CPU Basic, 2 vCPU, 16 GB RAM), or from the Cloud Run fallback (§10),
    meeting these acceptance criteria:**
    *   **One-click accuracy:** for each of the 4 evaluation areas (`pilot`,
        `donaustadt`, `favoriten`, `penzing`), 20 seeded single-pool queries are
        drawn from `swimming_pool_visible` objects in that area's train split.
        Results are ranked within that area's test grid, so the seed pool itself
        is never a result. A result is one candidate after the app's NMS (as in
        `/api/discover`); a hit is a top-10 candidate that overlaps a
        `swimming_pool_visible` object. Pass: median P@10 ≥ 0.7 in at least 3
        of the 4 areas.
    *   **Fallback if one-click fails (Q3):** the same seeds and hit rule with
        the trained finder at 2 Like + 2 Not labels, median P@10 ≥ 0.7 in at
        least 3 of 4 areas. If only this passes, the one-click criterion is
        dropped from G1, and the change is recorded here and in
        `docs/imagery_refresh.md`.
    *   **Showcase accuracy:** at least 8 of the first 12 gallery cards of the
        showcase overlap an FMZK pool. Checked by `make_preset.py` when the
        preset is built (on both stores if the swap of §3 is used), so the
        showcase box lies in one of the four evaluation areas.
    *   **Search time:** p95 of one search round, measured end to end at the
        client, below 1.5 s with one visitor, and below 3 s for each of two
        overlapping visitors. With the swap of §3, the same numbers are recorded
        during `loading` but are not a gate.
    *   **Map:** while a search runs, overlay-tile p95 is at most 100 ms above
        the idle overlay-tile p95. Base-map tiles come straight from the Vienna
        WMTS and are not measured.
    *   **Cold start:** the clock starts at the first request to the sleeping
        Space URL, measured at the client. In each of 5 cold starts the first
        search is answered within 60 s. With the swap of §3, all of Vienna is
        searchable within 5 min.
    *   **First-minute path:** a scripted run (open → showcase → click → label
        → train), timed from the page being ready, finishes in under 60 s. It
        checks timings and that the trained finder is used; it does not judge
        accuracy.
*   **G2. Vienna rebuilt on a summer flight** (`lb2022` or `lb2023`, chosen
    after a pilot build of both), with the codec and centre fitted outside all
    four test areas and then frozen. The pool evaluation labels carry a
    "visible in this flight" flag.
*   **G3. A first screen with:** a one-button showcase with pre-trained preset
    classes, plain labels ("Like this / Not this", "Find similar"), tuning
    controls under "Advanced", and a hint instead of an error for clicks
    outside the loaded area.
*   **G4. Classes that can be named, trained and kept**, in two stages: first
    one active class plus read-only presets; then several named classes.
    **Both stages are required before publishing.** A class is its labels; the
    server retrains it when it is loaded (0.2–0.5 s) and keeps the classifier
    in memory per label set. Sessions stay in the browser with export and
    import, and the page says that "saved" means "saved in this browser".
*   **G5. A README for a two-minute technical read:** pitch, Space link,
    offline/online diagram, results table (centring gain, compression
    trade-off, quick match against trained finder, spread across areas), the
    debiasing negative result, known limits, and one command per reported
    number.
*   **G6. A recorded decision on v1:** merge into v2 or archive with a pointer,
    using the criteria in the brief (v2 matches or beats v1 on v1's regions and
    covers every v1 feature in `docs/migration.md`).

## Non-Goals

*   **Graz and moving a trained class between cities.** Dropped on 2026-11-05.
    It needs a shared codec, a saved-classifier format tied to that codec, a
    Graz extraction and masking of the "2024" stamp in Graz basemap.at tiles.
*   **Paid Space hardware or persistent storage.**
*   **A new HF Space.** Since 2026-07-21, creating a Docker or Gradio Space
    needs a paid plan (hub-docs commit `34ee0f007d`, PR #2624); the account has
    none. v2 reuses v1's existing Space (§8).
*   **Positional (INSID3-style) debiasing in the demo.** Measured AP change
    ≤ 0.005 ([`docs/insid3.md`](../insid3.md)); it is reported in the README
    only.
*   **A switch between codecs or feature variants in the demo.** Only
    `pca256_int8` ships. The local multi-store support stays but is not exposed
    on the Space.
*   **Stride-8 extraction and higher-resolution inference** (deferred plan
    steps 3.3 and 3.4).
*   **The full evaluation grid** (retriever × variant × codec × selection) from
    plan Phase 4. Only the numbers the README reports are produced.
*   **Server-side accounts or shared storage of classes.**
*   **Saved classifier weights on the client.** A retrain takes 0.2–0.5 s.
*   **Neural-network inference on the Space.**
*   **A blog post.**

## Open Questions

*   **Q1. `lb2022` or `lb2023`?** Settled by the pilot build of both: visible
    pools by eye, one-click retrieval on visible pools, and image quality
    (`lb2023` looks darker with longer shadows).
*   **Q2. Which default area, and which lead example?** The showcase box must
    lie in one of the four evaluation areas, which have FMZK pool labels. If the
    swap of §3 is used, the default area ships inside the image (about 50 MB),
    and it must contain the showcase box and every preset label. It is chosen partly
    because pools in it are easy to see, and the README says so. Pools lead
    unless they fail the pool gate; red cars have no ground truth and are
    smaller than one patch.
*   **Q3. Is one-click accuracy reachable?** Quick match reached an AP (not
    P@10) of 0.21–0.32 on water on spring imagery. The one-click criterion of
    G1 may fail on summer imagery too. If it fails but the trained-finder
    fallback of G1 passes, the one-click criterion is dropped; if both fail,
    the lead example changes (pool gate, step 5.5 of the plan).
*   **Q4. What are the real free-Space limits, and which startup does that
    give?** Disk size, download speed from an HF Dataset and wake-up time are
    not measured. They are measured in the first Space trial on the current
    `lb2024` store, and they decide §3 at the end of step 7a.3. The same trial
    shows whether a free account can still rebuild the existing Docker Space;
    if not, the app moves to Cloud Run (§10).
*   **Q5. Merge or archive v1?** Decided in Phase 8 with the G6 criteria. The
    Space URL hosts v2 either way; Q5 decides the GitHub repository.

## Critical User Journeys (CUJs)

### CUJ 1: Recruiter wakes the Space and runs the showcase

*   **Given**: The Space is asleep. The visitor opens the link on a desktop
    browser.
*   **When**: The page loads and the visitor presses "Try it: find pools".
*   **Then**: Within 60 s of the first request the first search can be
    answered. The button flies to a known pool, runs the preset class, and
    shows a count and time (for example "312 similar spots, 0.8 s"). At least 8
    of the first 12 gallery cards overlap an FMZK pool.

### CUJ 2: Recruiter tries their own example

*   **Given**: The map is searchable. With the swap of §3, the rest of Vienna
    may still be downloading.
*   **When**: The visitor clicks an object (the first Like), then marks one
    more result "Like this" and two "Not this".
*   **Then**: Each label starts a new search; a newer label replaces an older
    search that has not started. Once the class has 2 Like and 2 Not labels,
    the app switches from quick match to the trained finder and returns new
    results within the G1 search time. A click outside the loaded area shows a
    hint, not an error. The map keeps panning while the search runs.

### CUJ 3: Two visitors at the same time

*   **Given**: One visitor's search is running.
*   **When**: A second visitor pans the map and starts a search.
*   **Then**: Both maps keep loading tiles. The second search waits behind the
    first; when it takes longer than 1.5 s, the status line shows "Waiting for
    another search…". A new
    label from the same visitor replaces their own search if it has not
    started.

### CUJ 4: Visitor keeps a class

*   **Given**: The visitor has trained a class named "pools".
*   **When**: They close the tab and reopen the Space later in the same
    browser, or export the session and import it elsewhere.
*   **Then**: The class and its labels come back and give the same results on
    the same store. A session from a store with a different zoom is refused
    with a message naming both zooms. A session from a store with the same zoom but a
    different schema id (for example built before the summer rebuild) keeps its
    labels; stored results are dropped and recomputed, and the page says so.

### CUJ 5: Technical reader checks the claims

*   **Given**: A reader opens the GitHub README.
*   **When**: They read the results table and pick one number.
*   **Then**: The README gives one command that reproduces that number, tagged
    with the store and imagery layer it was measured on.

### CUJ 6: Author rebuilds on a new imagery layer

*   **Given**: The pilot builds of `lb2022` and `lb2023` exist and one year is
    chosen.
*   **When**: The author runs the rebuild in the fixed order (download →
    extract → centre → codec fit and compress → freeze → eval → benchmarks).
*   **Then**: The served store and layer are pinned in `configs/deploy.yaml`.
    The app refuses to start if the store's layer and the base map layer
    differ.

## Technical Plan (Architecture)

The work splits into an **offline** part, which runs on the author's machine
with the GPU, and an **online** part, which runs on the Space with 2 CPU cores
and no torch. The two meet at one place: a feature store pinned by schema id
and published to an HF Dataset at a fixed revision.

```text
OFFLINE (local, RTX 4060)                          ONLINE (HF Space, CPU Basic)
─────────────────────────                          ────────────────────────────
WMTS lb2022 / lb2023 tiles                         Docker image
  │ download_region.py                               ├─ app code + static viewer
  ▼                                                  ├─ configs/presets/<name>.json (labels)
raw fp16 store (23 GB, local only)                   └─ [option 2] default store (~50 MB)
  │ fit_center.py   ── fitted outside all 4 test areas        │
  │ compress_store.py pca256_int8 ── same rule                │ startup (§3, decided by Q4)
  ▼          (FREEZE: codec + centre fixed from here)         ▼
deploy store (~2.8 GB) ─┬─ [option 2] make_default_store.py   loader thread:
                        │                                     │ download → open → preload
                        └─ publish_store.py ──► HF Dataset ───┤
                             (pinned revision)                ▼
                                                       serve full store ──► visitor
```

### 1. Imagery refresh and the freeze point (offline)

The summer layer is a new imagery source, not an edit of the old one. Because
`imagery_layer` is part of `FeatureSchema`, a new layer gives new schema ids for
the raw store, the centre and every codec store. The code therefore already
keeps `lb2024` and summer stores apart. Tiles are stored per layer
(`tile_root(layer)`), so the downloads do not overwrite each other either.

Steps, in this order:

1.  **Pilot build of both years.** New region files
    `vienna_pilot_inner_lb2022.yaml` and `vienna_pilot_inner_lb2023.yaml`
    (same bbox and zoom as `vienna_pilot_inner`, about 2.5k tiles each).
    Download, extract, fit a centre outside the pilot test area, then compare:
    pools visible by eye, one-click and 20-label retrieval on *visible* pools
    in the pilot area, and image quality. The author picks the year (Q1).
2.  **Full build of the chosen year** as `vienna_full_<year>.yaml`: download
    (about 40.7k tiles) → extract (about 1.5 h on the 4060, 23 GB) → fit the
    centre → fit the codec. Centre and codec are fitted on blocks outside **all
    four** test areas. Today `--exclude-eval` takes one area, so the current
    centre and codec were fitted on blocks that include three of the four test
    areas (the leakage caveat of plan step 4.1). It becomes a list.
3.  **Freeze.** From here on the deploy store and its codec fit are fixed.
    The schema id does not change with a refit (it hashes the settings, not the
    fitted values), so the freeze is held by two things: the Dataset revision
    pinned in `deploy.yaml`, and the `fit` provenance check in
    `compress_store.py`, which refuses to reuse a store fitted differently.
    Presets, the default store, the benchmarks and the README numbers are all
    produced from this one store. A refit means a new Dataset revision and
    redoing everything after the freeze.
4.  **Evaluation rebuild** on the new raw store (`make eval-data`), plus a
    **pool-visibility label**. A script marks each FMZK pool as visible when at
    least 30 % of the pixels inside its polygon are pool-blue in the chosen
    layer: hue 155–220°, saturation ≥ 0.25 and value ≥ 0.35 (HSV in 0–1). The
    hue range and the 30 % share are the brief's colour test; the saturation
    and value limits are defaults that the pilot notebook checks against the
    eye check, adjustable by flag and recorded in the output. The output is
    `data/eval/<layer>/<area>/pool_visibility.geojson`. A new category
    `swimming_pool_visible` in a new `configs/eval/vienna_<layer>.yaml` uses it.
    `swimming_pool` stays `evaluate: false`.
5.  **Pool gate.** With the frozen store, check the G1 one-click criterion and
    its trained-finder fallback on `swimming_pool_visible` in the four areas.
    If both fail, the lead example changes (Q2, Q3) before any Space work
    depends on pools.

The `lb2024` stores stay on disk until the summer store passes the gate; only
the raw store (23 GB) is a disk concern.

### 2. Deploy configuration the app reads

`configs/deploy.yaml` becomes the single source of what the Space serves. It
keeps its existing keys (`codec`, `fallback_quality`, `fallback_size`,
`raw_reference`) and gains:

```yaml
store: <schema_id of the frozen deploy store>
region: vienna_full_<year>             # basemap URL, layer, attribution
dataset: {repo: marco-willi/sat-finder-v2-data, revision: <commit sha>}
presets: [pools, ...]                  # files under configs/presets/; may be empty
# option 2 only (§3); option 2 is active iff default_store is set:
default_store: <schema_id>__default    # directory name of the subset in the image
default_blocks: [[bx, by], ...]        # the default area, in block indices
```

At startup, `app.py` reads it. Environment variables still override it for
local runs (`SATFINDER_FEATURES`, `SATFINDER_REGION`). The newest-directory
fallback is removed: with no config and no override, the app refuses to start.
The existing `check_region_layer` keeps refusing a basemap layer that differs
from the store's layer. With option 2, a new check refuses a default store
whose schema id differs from `store`.

### 3. Startup: decided by the Q4 trial

The first Space trial (step 7a.3 of the plan) runs the app on the existing
Space (v1 is restored afterwards, §8) with a load-then-serve start: download the deploy store from the Dataset,
preload it, then answer searches. It measures the time from the first request to
the sleeping Space to the first search answered, at the client. **If all 5 cold
starts take ≤ 50 s (10 s margin under G1), the Space uses option 1**; otherwise
it uses option 2. The result is recorded in `docs/space.md`. Preload alone took
35–44 s locally, so option 1 needs a download rate of roughly 100 MB/s or more
for 2.79 GB. If option 1 is chosen on `lb2024` and the summer store then misses
G1's cold start at the final check (step 7b.3), the Space switches to option 2
and step 7a.4 runs.

Option 2 is active if and only if `deploy.yaml` has `default_store`.

In both options the web server starts at once, and a loader thread does the
download, the open and the preload. `/api/health` answers from the first
second, so the page can show progress instead of a dead link.

**Option 1: load-then-serve (no default store).**

```text
t=0  container boots, serve ── phase "starting" (searches answer 503 {"phase": "starting"})
     └─ loader thread:
          snapshot_download(dataset.repo, revision, allow_patterns=store/**)
            (3 tries, backoff 5/20/60 s; on failure: phase "degraded")
          open_store(full) → preload (35–44 s locally) → check schema_id == deploy.store
          train presets
          holder.set(full)  ── phase "ready"
```

The page shows "Waking up… (n %)" from `/api/health` until `ready`.

**Option 2: default store and one swap.**

```text
t=0  container boots
     ├─ open default store from the image, preload (estimate: ~50 MB, <1 s)
     ├─ train presets on it
     ├─ serve  ── phase "default"
     └─ loader thread: as option 1 (phase "loading"), then
          train presets on the full store
          holder.set(full) under gate.exclusive()  ── phase "full"
```

*   **Default store.** A block subset of the frozen deploy store, written by
    `make_default_store.py`. It copies the store's metadata and codec files and
    the chosen blocks, so its schema id is identical to the full store's, and
    sessions, presets and hit patches stay valid across the swap. The size
    target is about 50 MB (roughly 10–12 blocks of 8×8 tiles, about
    2.5 × 3.3 km). The area itself is Q2.
*   **The swap.** A new `Variant` replaces the old one in the holder. Each
    `Variant` already has its own classifier cache, so classes retrain once on
    the full store. A heat-tile query registered before the swap keeps scoring
    its own store; the viewer re-registers on "All of Vienna loaded". The query
    id also hashes the number of blocks, because both stores share a schema id
    and a re-registration would otherwise return the default-store query.

**Both options.**

*   **Holder.** The app reads the served store through one object
    (`StoreHolder`) instead of the fixed `variants` dict built once in
    `create_app`. Every request reads the holder once at the start and uses
    that `Variant` until it finishes, so a request never mixes two stores. The
    variant switch (several stores side by side) stays for local use; the Space
    serves one.
*   **Background negatives.** Presets and visitor classes both use the existing
    random background sample from the served store. With option 2, presets are
    trained once on the default store at boot and once more after the swap;
    their results may shift slightly at that point, which is accepted.
*   **Health.** `/api/health` reports `phase` (option 1: `starting` | `ready` |
    `degraded`; option 2: `default` | `loading` | `full` | `degraded`), the
    served schema id, the number of blocks, the download progress, and timings
    (boot, download, preload, ready or swap). The viewer polls it for the
    status line and the loaded-area outline. The same numbers are the
    cold-start measurement in G1.

### 4. Concurrent searches (2 cores)

Today every endpoint is a plain `def`, so FastAPI runs them all in its shared
thread pool. A city-wide search, a classifier training run and a burst of
overlay tiles then compete for 2 cores and BLAS threads.

*   **One search worker.** City-wide work (`/api/discover`, `/api/compare`,
    `/api/topk`, `POST /api/presets/{name}/discover`, the legacy
    `/api/heatmap`, and the classifier training inside `/api/heat/query`, which
    trains the trained finder before it registers the overlay) is sent to a
    dedicated single-thread executor. At most one search runs at a time and
    gets both BLAS threads.
*   **One queued job per tab.** The viewer sends a `client_id` (random, per
    tab) and an increasing `seq`. The gate keeps `latest[client_id]`. When a
    job reaches the front of the queue and a newer `seq` exists for its
    client, it is skipped and answers `{"superseded": true}`, which the viewer
    ignores. A job that is already running finishes (at most one round, p95
    about 1.2 s). The queue therefore holds at most one job per honest tab, and
    once the store is ready no search is refused. A client that invents a new
    `client_id` per request is not bounded; see Risks & Mitigations.
*   **Overlay tiles bypass the queue, at bounded cost.** A heat tile at level
    k is built from 4^k blocks (`heat_tiles.py`, `MAX_K = 6`), so a coarse tile
    at city zoom can scan hundreds of blocks. On the Space the overlay is
    therefore capped at k ≤ 2: at most 16 blocks per tile, about 13 ms at the
    measured 0.8 ms per block. Tiles stay in the normal thread pool, so panning
    does not wait behind a search. Below that zoom the viewer hides the overlay
    and shows "Zoom in to see the overlay"; the gallery still covers the city.
    The **base map is fetched by the browser straight from the Vienna WMTS**
    and never touches the backend.

### 5. Preset classes and the showcase

*   A preset is a session export stored in `configs/presets/<name>.json`:
    name, schema id, labels, fixed params, plus a `showcase` block: where to
    fly (a box in global px) and the caption. Presets are label files; the
    server trains them when a store is ready and keeps their classifiers apart
    from the visitor-class cache. The showcase box lies in one of the four
    evaluation areas; with option 2 it and every preset label also lie inside
    `default_blocks`.
*   `GET /api/presets` lists them. `POST /api/presets/<name>/discover` runs a
    discovery round with the preset classifier trained at startup (no training
    on request).
*   The "Try it: find pools" button calls that endpoint, flies to the showcase
    box, shows the gallery and then the overlay, and prints the count and time
    from the response ("312 similar spots, 0.8 s").
*   Presets are read-only. "Use as starting point" copies one into the
    visitor's own class.

### 6. Classes and the session rule

Both stages are required before publishing. Stage 1 is built and tested first;
stage 2 builds on it.

**Stage 1: one active class.** One class plus the read-only presets.

*   **No format change.** Sessions stay at export version 1. A session holds
    its `zoom`, the `schema_id` it was built on, its labels and its
    `iterations`.
*   **Compatibility (labels survive rebuilds).**
    *   *Different `zoom`:* refused, with a message naming both zooms.
    *   *Same zoom, different `schema_id`:* labels are kept, stored
        `iterations` are cleared, `schema_id` is updated to the served store,
        and the response carries `reanchored: true`. The viewer then shows
        "labels from an older feature set; results recomputed".
    *   *Same `schema_id`:* loaded as it is.

    All planned stores share zoom, patch size and block size; the schema id
    covers the rest.
*   The rule is implemented once, server side (`annotations/sessions.py`). The
    viewer calls it through a new `POST /api/sessions/check` for
    browser-stored and imported sessions alike, so the local SQLite path and
    the browser path behave the same.
*   The page states that classes are "saved in this browser" and offers export
    and import.

**Stage 2: several named classes.**

*   **Class list.** The browser keeps several sessions (the viewer already
    keeps an index of sessions in `localStorage`). Each session is one named
    class and stores labels only. Switching class loads its labels; the server
    retrains on the next search (0.2–0.5 s) unless its classifier cache already
    holds that label set. Export writes one class per file, as today; an
    "Export all" writes a JSON list of sessions.

### 7. Plain-language viewer

Changes to `static/v2/index.html`:

*   **Wording.** "Like this / Not this" instead of positive/negative. "Find
    similar" instead of "Find candidates". "Quick match" and "Trained finder"
    instead of prototype and classifier.
*   **Hidden numbers.** Raw scores ("0.83 · 12p") are hidden; an overlay
    legend explains the colours.
*   **"Advanced" panel.** Thresholds, NMS, selection mode, classifier
    hyper-parameters and the compare view (`/api/compare`: quick match and
    trained finder side by side) move into a collapsed panel.
*   **Out-of-area click.** A click outside the loaded area shows a hint
    ("this part of Vienna is still loading" during option 2's `default` and
    `loading` phases, otherwise "outside the searchable area"), not the red 422
    error. The check runs in the browser against `blocks_px` (the top-left
    corner of each loaded block, in global px) from `/api/info`, which is
    re-fetched when the phase changes.
*   **Feedback while waiting.** A status line shows the load phase (from
    `/api/health`) and "Waiting for another search…" when a search request has
    been pending for more than 1.5 s (the browser cannot see the queue).
*   **Labelling without modifier keys.** A visible "Like this / Not this"
    toggle sets the label of the next click, so labelling works without
    Shift-click.
*   **Desktop only, stated.** When the viewport is narrower than 900 px or the
    device has no fine pointer (`matchMedia('(pointer: coarse)')` without a
    `(any-pointer: fine)` match), a dismissible banner says "Best on a desktop
    browser". The page still loads; there is no separate small-screen layout.
*   **Every label starts a search.** A map click, a box, or a "Like this /
    Not this" on gallery cards (a batch label counts as one change) starts a
    search after a 300 ms pause without further changes. The gallery is
    filled from `/api/discover` first; the overlay is registered
    (`/api/heat/query`) only after the gallery arrives. A newer change
    replaces a search that has not started (section 4), so fast labelling
    costs at most one running and one queued search. The "Find similar"
    button stays as a manual re-run. The status line names the method in use
    ("Quick match — add 2 Like / 2 Not to train a finder").

### 8. Container and Space

*   `pyproject.toml` gains an `app` dependency group (fastapi, uvicorn,
    numpy, scipy, pillow, pydantic, pyyaml, huggingface-hub) matching what
    `tests/test_online_imports.py` allows. The Dockerfile already asks for it.
*   The Dockerfile copies `configs/deploy.yaml`, `configs/presets/` and, with
    option 2, the default store into the image.
*   **Host: the existing Space `marco-willi/sat-finder`.** v1 runs there as a
    Docker Space on CPU Basic, created on 2026-01-04, before HF required a paid
    plan to create compute Spaces (2026-07-21). The docs gate only creating a
    Space, so v2 is pushed into this one, which also keeps the URL that
    recruiters already have. Whether a free account can still rebuild it is
    untested until step 7a.3; if it cannot, the app moves to Cloud Run (§10).
*   **v1 stays recoverable, but only by a git reset.** Before the first push,
    the Space repo's commit `486c1d68` (729 MB) was tagged `v1-final` and kept
    as a local snapshot in `data/v1_space/`. The Space repo is capped at 1 GB,
    and HF's commit check counts every file a commit brings in, even
    server-side copies of objects already in the history; v1 holds one
    684.6 MB file, so no API commit can bring v1 back (tested 2026-11-06).
    Restoring v1 means force-pushing `main` back to `486c1d68` with git
    (`make space-restore-v1` prints the commands; not tested whether HF allows
    it). The author kept v2 live after the first trial. Each push deletes the
    Space files that are not part of the upload, so v1's 1022 files do not
    linger next to v2.
*   **The first Space trial runs on the current `lb2024` store.** It can start
    before the summer rebuild. It measures disk (the docs give 50 GB of
    non-persistent disk), download speed from the HF Dataset, wake-up time,
    preload time and search p95 on real hardware (Q4), and it decides §3.
*   The app runs as one process (`app.py` passes the app object to
    `uvicorn.run`): the gate, the caches and the preloaded store live in that
    process.
*   The timing check of the publish gate is `scripts/e2e_ui.py` extended to the first-minute path
    (open → showcase → click → label → train) with timings, run against the
    Space URL.

### 9. README and v1

The README is rewritten for a two-minute technical read (G5). Every number in
it comes from a command listed next to it, run on the frozen store, and tagged
with the store id and layer. The v1 decision (G6, Q5) is recorded in the README
and in `docs/migration.md`.

### 10. Fallback host: Google Cloud Run

Used only if the existing Space cannot be rebuilt on a free account, or if it
misses G1 in a way Cloud Run would not. The same image runs unchanged; what
differs:

*   **Service settings:** 2 vCPU, 6 GiB memory, `min-instances 0` (scales to
    zero when idle), `max-instances 1` (the gate, caches and store are per
    process, and it caps the bill), instance-based billing
    (`--no-cpu-throttling`). Request-based billing would throttle the CPU
    between requests, which would stall the loader thread.
*   **Memory instead of disk:** Cloud Run's writable filesystem is held in
    memory, so the 2.8 GB download already sits in RAM. The app therefore skips
    the preload there (`SATFINDER_PRELOAD=0`), and 6 GiB covers the files plus
    the app. To be confirmed in the trial with peak memory.
*   **Cold start:** the same load-then-serve start as option 1 (container
    start, download from the Dataset, open). The swap of option 2 works the
    same way if needed.
*   **Cost (estimates, not verified against Google's own page):** the monthly
    free tier for instance-based billing is reported as about 240k vCPU-seconds
    and 450k GiB-seconds, roughly 18 instance-hours at this size; beyond it
    about $0.25 per instance-hour. A visit keeps the instance up until Cloud
    Run scales it down (about 15 minutes idle), so roughly 70 visits a month
    stay free.
*   **Costs to the design:** a new URL instead of v1's, a Google billing
    account, and a `make cloudrun-deploy` target (`gcloud run deploy --source
    .` with the settings above).

## Alternatives Considered

### Imagery and data

#### Alternative A: Keep the `lb2024` (spring) imagery

*   **Pros**: No rebuild. Every measured number (codec choice, AP tables,
    debiasing, per-area evaluation) stays valid.
*   **Cons**: Only 71 of 400 labelled pools look like water. The lead example
    fails.
*   **Reason for Rejection**: Rejected: the showcase depends on an example a
    visitor recognises at once, and in spring most pools are covered. A
    rebuild costs about 1.5 GPU hours, 23 GB and a rerun of every benchmark;
    the summer years show 2.3–2.5× more visible pools (brief §4).

#### Alternative B: Use the `lb` layer (currently the 2025 summer flight)

*   **Pros**: Summer imagery, most recent flight.
*   **Cons**: The layer is not tied to a year. 90 of 400 pools visible in the
    colour test, against 166–178 for 2022/2023.
*   **Reason for Rejection**: Rejected: when the city publishes 2026 under
    `lb`, the streamed base map and the stored features would show different
    images. It is also weaker on pools than both pinned summer years.

#### Alternative C: Use `lb2019` or `lb2020` (summer)

*   **Pros**: Summer flights.
*   **Cons**: A "ViennaGIS" watermark is printed into the image.
*   **Reason for Rejection**: Rejected: the watermark is visible content that
    the embeddings would pick up, as with the basemap.at stamp.

#### Alternative D: basemap.at as the Vienna source

*   **Pros**: One source for Vienna and Graz.
*   **Cons**: For Vienna it is the 2025 flight, with "2025" printed into the
    tiles.
*   **Reason for Rejection**: Rejected: the stamp would need masking, and the
    year-pinned Vienna WMTS has no stamp.

#### Alternative E: Pick the summer year without a pilot build

*   **Pros**: Saves one pilot build (about 2.5k tiles and a short extraction).
*   **Cons**: The year would rest on the colour test only. `lb2022` leads at
    the strict threshold, but `lb2023` was the earlier eye-check choice, and
    neither has been tested with retrieval.
*   **Reason for Rejection**: Rejected: a full rebuild costs about 1.5 GPU
    hours and 23 GB, and everything after the freeze depends on it. The pilot
    is the cheaper place to be wrong.

### Hosting and startup

#### Alternative F: Paid hardware or persistent storage

*   **Pros**: No re-download on wake-up; a warm Space could avoid the cold
    start entirely.
*   **Cons**: Ongoing cost for a demo with occasional visitors.
*   **Reason for Rejection**: Rejected: a persistent or upgraded Space costs
    money every month for a demo with occasional visitors, while a measured
    load-then-serve start or a small default area covers the first minute at no cost
    (§3).

#### Alternative G: A growing store, filled block by block

*   **Pros**: The city fills in gradually; partial results before the full
    download finishes.
*   **Cons**: The block index, the visible extent and three caches change while
    searches run. That needs a versioned index, cache keys that include it, and
    "partial results" messaging.
*   **Reason for Rejection**: Rejected: a single swap keeps every request on
    one consistent store. The cost is that nothing outside the default area
    works until the full store is ready.

#### Alternative H: Full index from the start, filled lazily

*   **Pros**: Fewest changes to the app; no swap.
*   **Cons**: "Not downloaded yet" looks the same as "outside Vienna" to the
    scoring code. It depends on the downloader writing files atomically.
*   **Reason for Rejection**: Rejected: results would be incomplete without
    anything in the code knowing it, while the UI claims all of Vienna.

#### Alternative W: A new HF Space for v2

*   **Pros**: v1 keeps running untouched while v2 is tested; no switch-over.
*   **Cons**: Since 2026-07-21 a new Docker Space needs PRO ($9 per month) on a
    personal account.
*   **Reason for Rejection**: Rejected: the existing Space is free, keeps the
    known URL, and v1 stays recoverable through the `v1-final` tag (§8).

#### Alternative X: An always-on small VPS (for example Hetzner CX23)

*   **Pros**: About €6 per month; no cold start at all, so §3 and Q4 mostly
    disappear.
*   **Cons**: 4 GB RAM is tight for the 2.8 GB preload; the author runs the
    server (Docker, TLS, updates); a new URL.
*   **Reason for Rejection**: Rejected for now: the existing Space costs
    nothing, and Cloud Run (§10) is the lower-maintenance fallback. Revisit if
    both fail the cold-start criterion.

#### Alternative Y: Google Cloud Run as the primary host

*   **Pros**: Scales to zero; a free monthly allowance; no HF plan rules.
*   **Cons**: The same cold-start problem as the Space; a billing account; a
    new URL.
*   **Reason for Rejection**: Not rejected: kept as the fallback (§10). The
    existing Space comes first because it is free and keeps the URL.

#### Alternative I: Build the default store and swap without measuring first

*   **Pros**: The first minute is covered whatever the Space limits turn out
    to be.
*   **Cons**: A second store, a swap, stale overlays and loader contention are
    built before anyone knows whether a plain load-then-serve start is fast enough.
*   **Reason for Rejection**: Rejected: one measurement in step 7a.3 decides
    whether the swap is needed (§3, option 1 against option 2).

### Classes and sessions

#### Alternative J: Presets as saved classifier weights

*   **Pros**: The showcase behaves the same before and after a swap, with no
    training at startup.
*   **Cons**: Adds a second class format tied to the codec and centre fit.
    Every refit invalidates the presets.
*   **Reason for Rejection**: Rejected: label files reuse the existing session
    format, and training a preset takes 0.2–0.5 s.

#### Alternative K: Labels as the source, weights as a cache (presets and classes)

*   **Pros**: Skips the retrain when a class is loaded.
*   **Cons**: Two code paths to build and test; the cache needs a fit
    fingerprint, a background fingerprint and a labels hash, and a forged or
    stale cache could disagree with the labels.
*   **Reason for Rejection**: Rejected: a retrain takes 0.2–0.5 s and the
    server already caches classifiers per label set; a client-side weight
    cache would add a trust boundary and a staleness risk for no visible gain.

#### Alternative L: Refuse any session from a different store

*   **Pros**: Strictest rule; a class never runs on features it was not built
    on.
*   **Cons**: Every rebuild, including the summer move and any codec refit
    published as a new store, invalidates every saved class.
*   **Reason for Rejection**: Rejected: boxes are map coordinates so that
    labels survive rebuilds. A strict rule throws that away.

#### Alternative M: Refuse across imagery layers, re-anchor within a layer

*   **Pros**: Blocks spring labels from being reused on summer imagery.
*   **Cons**: Needs a layer field and a migration rule for existing sessions.
    A visitor cannot carry a class to the new flight at all.
*   **Reason for Rejection**: Rejected: the zoom decides whether a box points
    to the same place; whether the imagery still matches is shown to the
    visitor as "results recomputed", not enforced.

#### Alternative N: Full multi-class workspace first

*   **Pros**: The complete feature from the start.
*   **Cons**: A one-minute visit uses one class at most; grouping and
    switching add work before anything is public.
*   **Reason for Rejection**: Rejected as an ordering only: one active class
    plus presets is built first, and the class list follows. Both are required
    before publishing.

### Scope of the demo

#### Alternative O: Graz-to-Vienna transfer

*   **Pros**: Shows that a class trained in one city works in another.
*   **Cons**: Needs one shared feature space (frozen Vienna codec and centre for
    Graz, or raw-space weights), a saved-classifier format, a full Graz
    extraction, a region selector, and masking of the "2024" stamp in Graz
    basemap.at tiles.
*   **Reason for Rejection**: Deferred, not rejected (2026-11-05): it needs
    all of the Cons above, which is more than the publish path can carry. See
    `concepts_brief.md` §2–3.

#### Alternative P: Fit a separate codec for Graz

*   **Pros**: Each city gets its best compression.
*   **Cons**: Weights trained on one city's codec mean nothing in the other.
*   **Reason for Rejection**: Rejected: it rules out transfer, the only reason
    to add Graz.

#### Alternative Q: Positional (INSID3-style) debiasing in the demo

*   **Pros**: Removes a measurable positional component (1.24 % of variance).
*   **Cons**: AP change ≤ 0.005 in the benchmark.
*   **Reason for Rejection**: Rejected: no measurable gain. It is reported in
    the README as a negative result.

#### Alternative R: A codec or variant switch in the demo

*   **Pros**: Shows the compression trade-off live.
*   **Cons**: Comparing codecs is not what a one-minute visitor came for. A
    second store doubles download and RAM.
*   **Reason for Rejection**: Rejected: compression is what makes city-wide
    search possible on 2 cores; the README reports the comparison.

#### Alternative S: Return to Gradio for the UI

*   **Pros**: The framework named in AGENTS.md; built-in Space conventions.
*   **Cons**: The custom OpenSeadragon viewer already does the map, gallery,
    batch review and tiled overlay.
*   **Reason for Rejection**: Rejected: Gradio would add a layer without
    adding capability. AGENTS.md is updated instead.

### Concurrency

#### Alternative T: Keep the shared thread pool and only limit BLAS threads

*   **Pros**: No new code.
*   **Cons**: Two searches still run at the same time on 2 cores.
*   **Reason for Rejection**: Rejected: two scans running at once on 2 cores
    oversubscribe the BLAS threads; splitting one scan over two threads already
    made it slower (2.3 s instead of about 1 s, `docs/compression_benchmark.md`,
    B.8). Step 7a.3 measures two overlapping searches directly.

#### Alternative U: A separate small thread pool for overlay tiles

*   **Pros**: Bounds the CPU that a burst of tile requests can take from a
    running search (proposed in the brief, §6).
*   **Cons**: New executor code; tiles in a burst arrive one after another,
    and queued tiles of a superseded query must be dropped.
*   **Reason for Rejection**: Rejected for now: with the overlay capped at
    k ≤ 2, a tile scans at most 16 blocks, so tiles stay in FastAPI's default
    pool (§4). If search p95 with a 50-tile burst does not stay within the G1
    search time, or tile p95 misses the G1 Map bound, this alternative is the
    fallback.

#### Alternative V: Cancel a running search when a newer label arrives

*   **Pros**: A fast labeller waits at most one block, not one round.
*   **Cons**: Needs a stop flag through `scan_store`, a 409 response, and a
    busy protocol with retries; training still cannot be interrupted.
*   **Reason for Rejection**: Rejected: skipping queued superseded jobs (§4)
    bounds the wait at one round plus one training run (about 1.7 s) with no
    change to the scan.

--------------------------------------------------------------------------------

## Risks & Mitigations

*   **The free account cannot rebuild the existing Space.** HF gates creating
    compute Spaces since 2026-07-21; whether rebuilding an existing one is also
    gated is not documented. *Mitigation:* the first push in step 7a.3 tests
    it, with v1 tagged first; if the push or the build is refused, restore v1
    and move to Cloud Run (§10).
*   **HF later stops existing free compute Spaces.** *Mitigation:* the same
    Cloud Run fallback; the image does not depend on the host.
*   **v2 runs on the live URL before it passes G1.** Visitors meet the
    `lb2024` v2 with slower searches than G1 asks for. *Mitigation:* accepted
    by the author (2026-11-06); v2 already works end to end there.
*   **The Space repo is capped at 1 GB.** Restoring v1 by commit is impossible
    (its largest file is 684.6 MB), and every file pushed counts against the
    cap. *Mitigation:* v2 pushes are small (the store lives in the Dataset);
    v1 only by a git reset to `v1-final`.

*   **Disk for the download.** The download needs about 2.8 GB of the
    ephemeral disk, which is not yet measured. *Mitigation:* measured in step
    7a.3 (Q4); if it does not fit, ship the `pca128_int8` store (1.3 GB, 5–15 %
    lower classifier AP; `fallback_size` in `deploy.yaml`), which needs a new
    pool gate run. z17 is the last resort: it changes the zoom, so every saved
    session is refused and extraction, pool gate and benchmarks rerun.
*   **Search time misses G1 on the Space.** *Mitigation:* the same
    `pca128_int8` fallback (measured at about 1.1 s per query, B.8), with a new
    pool gate run.
*   **Memory during the swap (option 2).** Preload copies the encoded payload
    into RAM (about 2.8 GB) while the default store (about 50 MB) is still
    live. *Mitigation:* that fits in 16 GB; the trial records peak RSS.
*   **Loader contention (option 2).** The loader competes with searches for the
    2 cores for about one minute. *Mitigation:* measured with
    `bench_discover.py --url` during `loading`; if search p95 misses G1, the
    loader thread runs at lower OS priority (`os.nice`).
*   **Swap wait (option 2).** The swap takes `gate.exclusive()`, so a search
    running at swap time finishes on the old store first. *Mitigation:* the
    wait is at most one round (p95 about 1.2 s) and happens once per wake-up.
*   **Wait for a fast labeller.** A running search is never interrupted.
    *Mitigation:* the worst-case wait for a new label is one round plus one
    training run (about 1.7 s); queued superseded jobs are skipped.
*   **Showcase shift after the swap (option 2).** Presets retrain on the full
    store, so the showcase can change slightly. *Mitigation:* accepted; the
    showcase check of G1 runs on both the default and the full store.
*   **Re-anchored labels can be wrong on new imagery.** The page says the
    results were recomputed. It cannot tell whether a label still fits the new
    imagery. *Mitigation:* accepted; the page says so.
*   **Vienna WMTS.** The base map is streamed from the city's WMTS. If it is
    down or its terms change, the map is blank while search still works.
    *Mitigation:* host a coarse tile pyramid of the served layer ourselves.
*   **Abuse of the public endpoints.** *Mitigation:* imports are validated by
    the existing pydantic models; at most 200 labels per session; a label box
    of at most 4 × 4 blocks; request bodies of at most 1 MB; an import list of
    at most 50 sessions.
*   **Unbounded search queue.** The one-job-per-tab bound relies on a
    `client_id` that the browser invents, so a script sending a fresh id per
    request can grow the queue, and honest overlapping traffic has no wait
    limit. *Mitigation:* accepted for a demo with occasional visitors (A3: no
    request is refused). If it shows up in the logs, a per-job deadline (skip
    a job that waited longer than 30 s, answering `superseded`) keeps that
    rule.
*   **Deploy invariant.** The gate, the caches and the preloaded store are per
    process. *Mitigation:* `app.py` calls `uvicorn.run(app, ...)` with an app
    object, which already rules out more than one worker; `tests/test_deploy.py`
    checks that `app.py` keeps doing so.
*   **Unmeasured accuracy and limits.** Q3 (one-click accuracy) and Q4 (Space
    limits) can change the plan. *Mitigation:* both are measured before any
    work depends on them (steps 5.5 and 7a.3).

## Non-Functional Requirements

*   **Performance.** As G1: search p95 end to end below 1.5 s for one visitor
    and below 3 s for each of two overlapping visitors; overlay-tile p95 during
    a search at most 100 ms above idle; first search answered within 60 s of
    the first request in each of 5 cold starts, and with option 2 all of Vienna
    within 5 min. Measured on the
    Space, not only in the local 2-core emulation.
*   **Memory and disk.** Full store preloaded (about 2.8 GB), plus the default
    store (about 50 MB) with option 2, in 16 GB RAM. About 2.8 GB of ephemeral
    disk for the download (Q4).
*   **Privacy.** No server-side storage of visitor classes on the Space.
    Classes live in the visitor's browser; the server keeps only short-lived
    in-memory caches (classifier, heat tiles).
*   **Licensing and attribution.** Imagery and evaluation labels are Stadt Wien
    open data (CC BY 4.0). The attribution string comes from the region file
    of the served layer and is shown on the map and in the README. The DINOv3
    licence allows publishing the derived features, on condition that DINOv3 is
    credited. The Dataset is public. Its card, the Space card and the README
    therefore name DINOv3 (`vit_large_patch16_dinov3.sat493m`, Meta) with a
    link to the model and its licence, next to the Stadt Wien attribution.
*   **Rollout and rollback.** The served store is pinned by schema id and
    Dataset revision in `configs/deploy.yaml`. Rolling back v2 means pushing the
    previous `deploy.yaml` (and, with option 2, the default store) to the
    Space; the Dataset keeps every revision. Rolling back to v1 means `make
    space-restore-v1` (a git reset to the `v1-final` tag, §8). Since
    2026-11-06 the Space shows v2.

--------------------------------------------------------------------------------

## Additional Resources

*   [`concepts_brief.md`](../egm/concepts_brief.md) — predecessor brief (2026-11-05).
*   [`.pi/plans/PLAN_IMPLEMENTATION.md`](../../.pi/plans/PLAN_IMPLEMENTATION.md) —
    the step plan this design extends; its Phase 5 is replaced.
*   [`docs/compression_benchmark.md`](../compression_benchmark.md) — codec
    choice, water AP figures and the B.8 latency numbers.
*   [`docs/insid3.md`](../insid3.md) — debiasing negative result.
*   [`docs/migration.md`](../migration.md) — v1 feature list (G6 criteria).
*   [`.agents/skills/huggingface-gradio/`](../../.agents/skills/huggingface-gradio/)
    — vendored HF skill (AGENTS.md convention).

## Future Improvements

*   **Graz and cross-city transfer.** Needs the shared codec, a saved-weights
    format with a fit fingerprint (which this design does not build), Graz
    extraction and stamp masking (brief §2–3).
*   **Phone layout.** A narrow-screen layout with the showcase and tap-to-label
    (rejected for now in favour of a "desktop only" banner).
*   **Partial results while the city downloads** (growing store, Alternative G),
    if option 2 is used and the measured swap time turns out to be long.
*   **Full evaluation grid** (plan Phase 4.2–4.4) beyond the numbers the
    README needs.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

The work runs in five phases. They replace Phase 5 in
`PLAN_IMPLEMENTATION.md`. Order:

*   **Phase 7a** (container and Space trial, on `lb2024`) comes first. It owns
    the deploy config, the store holder, the new `create_app` signature and the
    tools that measure the Space, and it ends with the startup decision of §3
    (Q4).
*   **Phase 5** (imagery refresh) has no dependency on Phase 7a and runs in
    parallel with 7a and 6; it touches only offline code.
*   **Phase 6** (classes and plain UI) builds on 7a's `create_app` signature.
*   **Phase 7b** (public Space, G1 gate) needs 5, 6 and 7a.
*   **Phase 8** (README and v1) comes last.

Each phase ends with a testable outcome. Phases that add or change core logic
in files listed in `.pi/review/core.md` first update that manifest and end with
a suggestion to run `/review-core <phase>` in a fresh session (AGENTS.md); the
implementation session does not run it.

```text
Phase 7a Container + Space trial ──► Phase 6  Classes + plain UI ──┐
Phase 5  Imagery refresh (parallel) ───────────────────────────────┼──► Phase 7b  Public Space (G1) ──► Phase 8  README + v1
```

Open questions settled during implementation:

*   **Q1** (year) by the author at the end of step 5.1, from the pilot numbers.
*   **Q2** (default area, lead example) at step 5.5 and step 7b.1.
*   **Q3** (one-click accuracy) by measurement at the pool gate, step 5.5.
*   **Q4** (Space limits, startup option) by measurement at the end of step
    7a.3.
*   **Q5** (v1) by the author in Phase 8.

Each answer is written into `docs/imagery_refresh.md`, `docs/space.md` or (Q5)
`docs/migration.md`, and into `configs/deploy.yaml` where it is a setting.

**Placeholder.** `<layer>` is the summer layer chosen in Q1 (`lb2022` or
`lb2023`), for example `configs/regions/vienna_full_<layer>.yaml`.

### Phase 7a — Container and Space trial (on `lb2024`, no dependency on Phase 5)

**Step 7a.0 — Review manifest.** In `.pi/review/core.md`, replace the
"Variant switch (app)" row with an **Online runtime** row for
`app/runtime.py` (holder, phase, loader) and `app/api.py` (holder wiring), and
add `app/search_gate.py` `exclusive()` if step 7a.4 runs. Phase 6 extends the
row (item 34).

**Step 7a.1 — Build (items 1–14).**

#### 1. `pyproject.toml` and `uv.lock` (Modify)

*   **Type / Scope**: Build configuration.
*   **Proposed Changes**: New dependency group `app = ["fastapi", "uvicorn",
    "numpy", "scipy", "pillow", "pydantic", "pyyaml", "huggingface-hub"]`
    (versions as already locked). `huggingface-hub` stays in `offline` too.
    Regenerate `uv.lock` with `uv lock`. Why: the Dockerfile asks for `--group
    app`, which does not exist, so the build fails today.

#### 2. `src/satfinder/deploy.py` (Create)

*   **Type / Scope**: Python module (online).
*   **Proposed Changes**: Pydantic `DeployConfig` (`codec`, `store`, `region`,
    `dataset: {repo: str, revision: str | None = None}`, `presets: list[str] =
    []`, optional `default_store` and `default_blocks`, plus the existing
    `fallback_quality`, `fallback_size` and `raw_reference` keys as optional),
    a property `option2 = default_store is not None`, and
    `load_deploy(path=REPO_ROOT/"configs/deploy.yaml")`. A `revision` of `None`
    is valid in the file; the app refuses to download without one (item 6).

#### 3. `configs/deploy.yaml` and `configs/presets/.gitkeep` (Modify / Create)

*   **Type / Scope**: Config.
*   **Proposed Changes**: New keys as in Technical Plan §2. For 7a they point
    to the current `lb2024` `pca256_int8` store and region `vienna_full`, with
    `presets: []` and no `revision` until step 7a.3 publishes the store.
    `default_store` and `default_blocks` are added only in step 7a.4. The
    summer store is written in 7b.1. `configs/presets/.gitkeep` keeps the
    directory present so the Dockerfile `COPY` works before the first preset
    exists.

#### 4. `src/satfinder/app/runtime.py` (Create)

*   **Type / Scope**: Python module (online, core: online runtime).
*   **Proposed Changes**:
    *   `StoreHolder` owns the served variants and the load state:
        *   `variants() -> dict[str, Variant]` and `current(name=None) ->
            Variant | None` (the first variant, or the named one; `None` while
            nothing is loaded). Several variants are kept for local
            `serve.py --features a b`; the Space has one.
        *   `set(variant)` replaces the served variant. With option 2 it runs
            under `gate.exclusive()` (item 17).
        *   `phase: Phase` and `progress: tuple[int, int] | None` (bytes done,
            bytes total).
    *   `Phase` enum: `starting`, `ready`, `default`, `loading`, `full`,
        `degraded`. Who sets what: `app.py` sets `starting` (option 1) or
        `default` (option 2, after the default store is set); the Loader sets
        `loading` when it starts under option 2, `ready` or `full` after
        `set`, and `degraded` on any failure. A holder built from a fixed store
        (`serve.py`, tests) starts in `ready`.
    *   `Loader(thread)`:
        *   runs `huggingface_hub.snapshot_download(repo_id, repo_type="dataset",
            revision, allow_patterns=f"{store}/**",
            local_dir=data_dir()/"features")`, with 3 attempts in total and 5 s
            and 20 s backoff between them (the backoff is a constructor argument,
            so tests pass zeros). The Dataset path `<schema_id>/` lands at
            `features/<schema_id>/`, where `open_store` looks;
        *   writes `holder.progress` every 2 s from the on-disk size of
            `features/<store>/` against the total of the file sizes from
            `HfApi().list_repo_tree(..., recursive=True)`;
        *   then runs `open_store`, checks the schema id against `deploy.store`,
            runs `check_region_layer` against the store's layer, preloads, calls
            `on_ready(variant)` (presets train there, Phase 6), and calls
            `holder.set`.
    *   Timings go into a `Timings` dataclass: boot, download start and end,
        preload, ready or swap.
    *   Any exception sets `degraded`, keeps whatever is served, and logs it.

#### 5. `src/satfinder/app/api.py` (Modify, first part)

*   **Type / Scope**: FastAPI app.
*   **Proposed Changes**:
    *   **Signature:** `create_app(holder: StoreHolder, *, timings=None,
        wmts_template, attribution="", static_dir=None, sessions=None)`. The
        old first argument (one `FeatureStore` or a `{name: store}` dict) is
        still accepted and wrapped in a fixed holder, so the existing callers
        keep working: `app.py`, `scripts/serve.py`,
        `scripts/bench_discover.py`, `tests/app/test_api.py`,
        `tests/app/test_heat_tiles.py`, `tests/app/test_api_discover.py`.
        Per-variant routing and the 404 for an unknown variant stay
        (`get(name)` reads `holder.current(name)`).
    *   Every endpoint reads the holder once at the start. While
        `holder.current()` is `None` (phase `starting`), these endpoints answer
        `JSONResponse(status_code=503, content={"phase": "starting"})`:
        `/api/discover`, `/api/compare`, `/api/topk`, `/api/heatmap`,
        `/api/heat/query`, the heat tile route and (Phase 6) the preset and
        session-check endpoints.
    *   **`/api/health`:** keeps `"status": "ok"` and adds `phase`,
        `schema_id`, `n_blocks`, `timings` and `download_progress` (from
        `holder.progress`).
    *   **`/api/info`:** adds `phase`. During `starting` it returns only the
        fields that need no store (`phase`, `wmts_template`, `attribution`,
        `default_params`, `sessions_enabled`).

#### 6. `app.py` (Modify)

*   **Type / Scope**: Entry point.
*   **Proposed Changes**:
    *   Load `DeployConfig`. `SATFINDER_FEATURES` (a store directory name under
        `data_dir()/"features"`) and `SATFINDER_REGION` still override it
        locally. `SATFINDER_PRELOAD=0` skips the preload (Cloud Run, §10,
        where the downloaded files already sit in memory); by default the
        deploy path preloads.
    *   Build the `StoreHolder`, `Timings` and `create_app`.
    *   With `SATFINDER_NO_DOWNLOAD=1` (tests, local, the offline build check):
        open `data_dir()/"features"/<store>` directly, run
        `check_region_layer`, preload, set it, phase `ready`. Otherwise start
        the `Loader`; with `dataset.revision` unset, refuse to start.
    *   Option 2 only: first open the default store from
        `SATFINDER_DEFAULT_DIR/<default_store>`, check that its schema id
        equals `store`, run `check_region_layer` on it, preload it, set it
        (phase `default`), then start the Loader. With
        `SATFINDER_NO_DOWNLOAD=1` it stays in `default`.
    *   Remove the newest-directory fallback.
    *   Keep `uvicorn.run(app, ...)` with the app object (one process).

#### 7. `scripts/serve.py` (Modify)

*   **Type / Scope**: Local entry point.
*   **Proposed Changes**: Default `--features` and `--region` from
    `deploy.yaml` instead of the newest directory. Wraps the stores in a fixed
    `StoreHolder`, so local runs use the same request path as the Space.

#### 8. `scripts/publish_store.py` (Create)

*   **Type / Scope**: Offline script.
*   **Proposed Changes**: Creates the public Dataset repo `dataset.repo` if
    missing, with a card that carries the Stadt Wien CC BY 4.0 attribution and
    the DINOv3 credit (NFR Licensing). Uploads one store directory with
    `HfApi().upload_folder(folder_path=<store dir>, path_in_repo=<schema_id>,
    repo_type="dataset")` and prints the returned commit sha
    (`CommitInfo.oid`), which the author copies into `deploy.yaml`
    (`dataset.revision`). It refuses to upload a raw store: one whose schema
    has no codec, or whose directory is larger than 10 GB.

#### 9. `Dockerfile` (Modify)

*   **Type / Scope**: Container.
*   **Proposed Changes**:
    *   One `COPY` per directory: `COPY configs/deploy.yaml configs/`,
        `COPY configs/presets/ configs/presets/`, `COPY configs/regions/
        configs/regions/`.
    *   `ENV SATFINDER_DATA_DIR=/data HF_HOME=/data/.hf` (so the Hub cache does
        not land inside `features/`).
    *   `RUN useradd -m -u 1000 user && mkdir -p /data && chown user /data`,
        then `USER user` (HF Spaces run as uid 1000).
    *   The `uv sync --group app` line stays and now resolves. The `CMD` stays
        (`python app.py`).
    *   Option 2 only: `COPY data/default/ /app/default/` and
        `ENV SATFINDER_DEFAULT_DIR=/app/default`.

#### 10. `space/README.md` (Create)

*   **Type / Scope**: Space card.
*   **Proposed Changes**: HF front matter (`title`, `sdk: docker`,
    `app_port: 7860`, `license: mit`), a short description, the Stadt Wien
    attribution, the DINOv3 credit, and a link to the GitHub repo. It replaces
    v1's README on the existing Space. Why: the GitHub README should not start
    with YAML front matter; the push target copies this file as the Space's
    `README.md`.

#### 11. `Makefile` (Modify, deploy targets)

*   **Type / Scope**: Build configuration.
*   **Proposed Changes**:
    *   `SPACE ?= marco-willi/sat-finder` (v1's existing Space, §8).
    *   `publish-store` (calls `publish_store.py` on the `deploy.yaml` store).
    *   `docker` (build and run with `--cpus=2 --memory=16g`).
    *   `space-backup-v1`, `space-push`, `space-restore-v1` call
        `scripts/space_push.py` (new). `backup-v1` tags the Space's current
        commit `v1-final` (`HfApi().create_tag`) and downloads that revision to
        `data/v1_space/`. `push` writes ONE commit (`HfApi().create_commit`):
        `Dockerfile`, `pyproject.toml`, `uv.lock`, `app.py`, `src/**` (without
        `src/satfinder/v1/`), `static/**`, `configs/deploy.yaml`,
        `configs/presets/**`, `configs/regions/**`, with option 2 also
        `data/default/**`, plus `space/README.md` as `README.md`, and deletes
        every other Space file (v1's). One commit matters: a separate README
        commit would leave the Space without its `sdk: docker` front matter for
        one build. `push` refuses to run before the `v1-final` tag exists.
        `restore-v1` writes the snapshot back the same way.
    *   `cloudrun-deploy` (fallback only, §10): `gcloud run deploy satfinder
        --source . --cpu 2 --memory 6Gi --min-instances 0 --max-instances 1
        --no-cpu-throttling --set-env-vars SATFINDER_PRELOAD=0`.
    *   `e2e` and `e2e-space URL=... [COLD=1]` (passes `--cold` to the script
        when `COLD=1`).
    *   `serve` passes `--region $(SERVE_REGION)` only when `SERVE_REGION` is
        non-empty (`SERVE_REGION ?=`, empty by default), so `deploy.yaml`
        decides by default. `REGION` stays for `data` and `extract`.
    *   Option 2 only: `default-store` (calls `make_default_store.py` with the
        `deploy.yaml` values; needs the deploy store locally).

#### 12. `scripts/e2e_ui.py` (Modify, first part)

*   **Type / Scope**: Browser test (Playwright, not pytest).
*   **Proposed Changes**: `--url` (default localhost) and `--cold`. With
    `--cold` the script first requests the sleeping Space URL, records that
    time as the clock start, polls `/api/health` until `ready`, `default` or
    `full`, then sends one quick-match search and records "first search
    answered". The existing scenario is kept. Writes a JSON report to
    `logs/e2e/<timestamp>.json`.

#### 13. `scripts/bench_discover.py` (Modify)

*   **Type / Scope**: Benchmark script.
*   **Proposed Changes**:
    *   `--url` to run against a live server. In that mode the seed boxes come
        from a `--seeds-file` JSON of label sets (written once locally from
        the store with the existing seed code), and the script does not pin
        CPUs.
    *   `--concurrency 2` runs two clients; `--tile-burst 50` fetches 50
        overlay tiles at level k ≤ 2 around each client's seed box at the same
        time.
    *   It reports p50 and p95 of search rounds measured end to end at the
        client, the superseded rate, and idle and busy p95 of tile latency.

#### 14. `.agents/skills/<hf-hub-skill>/` (Create, if one exists upstream)

*   **Type / Scope**: Vendored skill (AGENTS.md convention).
*   **Proposed Changes**: Check `huggingface/skills` for a skill covering the
    `hf` CLI, Dataset upload or Docker Spaces, and vendor it next to
    `huggingface-gradio`. If none fits, record that in `docs/space.md`.

**Step 7a.2 — Docs skeleton.**

#### 15. `docs/space.md` (Create)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**:
    *   **Measured Space limits (Q4):** disk, download rate, wake-up, preload,
        peak RSS, and search p95 with one and with two clients.
    *   **Startup decision:** first request to first search answered for each
        of 5 cold starts, and the option chosen (§3).
    *   **The data path:** Dataset repo, revision, and with option 2 the
        default store.
    *   **Host check:** whether the free account could rebuild the existing
        Space, the `v1-final` tag, and each trial with its restore.
    *   **The deploy and rollback procedure:** push the previous `deploy.yaml`
        (and default store); `make space-restore-v1` for v1.

**Step 7a.3 — Trial.** In this order:

1.  **Local:** `make publish-store` publishes the current `lb2024` store to the
    public Dataset; pin the printed revision in `deploy.yaml`. Build the image
    from a clean checkout and run it with `make docker`; it must download,
    preload and answer a search.
2.  **Back up v1:** `make space-backup-v1` (tag `v1-final`, local snapshot).
3.  **Push and rebuild check:** `make space-push`. If the upload or the build is
    refused, run `make space-restore-v1` and go to step 7a.5.
4.  **Measure:** let the Space sleep and run `make e2e-space
    URL=https://marco-willi-sat-finder.hf.space COLD=1` 5 times; run
    `bench_discover.py --url <space>` with one client and with
    `--concurrency 2 --tile-burst 50`. Write every measurement listed in item
    15 into `docs/space.md`.
5.  **Restore v1 or keep v2:** done 2026-11-06 — v2 kept (the restore commit is
    refused by the 1 GB limit; a git reset is the only way back, §8).

**Decide §3:** all 5 cold starts ≤ 50 s → option 1; otherwise option 2, and
step 7a.4 follows.

**Step 7a.5 — Cloud Run fallback (only if step 7a.3 shows the Space cannot be
rebuilt).** Create a Google Cloud project with billing and a budget alert,
`make cloudrun-deploy`, then the measurements of step 7a.3 against the Cloud
Run URL, with peak memory. Record them and the cost of the trial in
`docs/space.md`. From then on, "the Space" in this plan means the Cloud Run
service.

**Step 7a.4 — Option 2 only.** Items 16–19, plus the option-2 parts of items
3, 4, 6, 9, 11 and 20. The provisional default area for the `lb2024` trial is
the 12 blocks around the pilot area's centre, written by `make default-store`;
7b.1 replaces it. Then rerun the cold starts of step 7a.3 and record them.

#### 16. `scripts/make_default_store.py` (Create, option 2 only)

*   **Type / Scope**: Offline script.
*   **Proposed Changes**: Input: a source store directory and either a block
    list or a lat/lon bbox. Output: `data/default/<schema_id>__default/`. It
    copies `schema.json`, `codec.json`, `codec_state.npz`, `center.json` and
    `center.npy` if present, the `blocks.jsonl` lines of the kept blocks, and
    for each kept block the exact files `z{zoom}/<bx>_<by>.npy` (the `data`
    payload, which has no suffix; `codec_store.py:28`) and
    `z{zoom}/<bx>_<by>.{scale,norm,invn}.npy` where present. No prefix glob:
    `1_2*` would also match `1_23.npy`. It checks that the copy opens with
    `open_store`, that its schema id equals the source's, that `codec.json` and
    `codec_state.npz` are byte-identical to the source's, and that one search
    runs on it. It refuses an empty block list with a non-zero exit. It prints
    the size and the block list for `deploy.yaml`.

#### 17. `src/satfinder/app/search_gate.py` (Create, `exclusive()` part)

*   **Type / Scope**: Python module (online, core: online runtime).
*   **Proposed Changes**: Option 2 needs `gate.exclusive()` for the swap
    (item 4). It is built here only if 7a.4 runs; the rest of the gate is
    Phase 6 (item 37). `exclusive()` is a synchronous context manager, because
    the Loader thread calls it: it submits a blocker job to the single-thread
    executor and waits until that job starts, so the running job finishes
    first and queued jobs run after the swap.

#### 18. `src/satfinder/app/heat_tiles.py` (Modify)

*   **Type / Scope**: Python module.
*   **Proposed Changes**:
    *   `HeatTiles(max_k=MAX_K)`. The Space passes `max_k=2`; a tile request
        above it answers 404, and `/api/info` reports `max_overlay_k` so the
        viewer hides the overlay below that zoom (§4).
    *   Option 2 only: the query id also hashes `len(store)`. Why: the default
        and the full store share the schema id, and `register` returns an
        existing query with the same id (`heat_tiles.py:78-84`). A query
        registered before the swap keeps its own store.

#### 19. `.dockerignore` (Modify, option 2 only)

*   **Type / Scope**: Container.
*   **Proposed Changes**: Keep `data` excluded but add `!data/default/`, so
    only the default store enters the build context.

#### 20. Phase 7a tests

*   **`tests/app/test_runtime.py`** (Create): with a fake downloader writing a
    synthetic store and zero backoff, the phase goes `starting` → `ready`;
    the listed endpoints answer 503 with body `{"phase": "starting"}` before
    that; `/api/info` during `starting` has only the static fields;
    `download_progress` moves from 0 to the total; downloader failure on all 3
    attempts → `degraded`; schema id mismatch → `degraded`; layer mismatch
    with the region → `degraded`. Option 2: the phase goes `default` →
    `loading` → `full`; after the swap `/api/info` lists the full blocks; a
    request started before the swap finishes on the old store (asserted on
    `n_blocks`); a heat query registered after the swap scores the full store.
*   **`tests/app/test_api.py`** (Modify): the `/api/health` assertion at line
    47 checks `status == "ok"` plus the new fields; per-variant routing still
    works through the holder.
*   **`tests/app/test_heat_tiles.py`** (Modify): a tile above `max_k` answers
    404.
*   **`tests/test_deploy.py`** (Create): `configs/deploy.yaml` validates as
    `DeployConfig`; an empty `presets` list and an unset `revision` are valid.
    The region's layer exists, and each listed preset file exists. When the
    store directory is present locally: its layer equals the region's layer,
    and with option 2 `default_blocks` is a subset of its blocks (skipped
    without data). `app.py` passes the app object to `uvicorn.run`.
*   **`tests/test_app_entry.py`** (Create): `app.py` with
    `SATFINDER_NO_DOWNLOAD=1` and a synthetic store reaches `ready`; without a
    config and without an override it refuses to start; without
    `SATFINDER_NO_DOWNLOAD` and without a revision it refuses to start.
*   **`tests/scripts/test_publish_store.py`** (Create): a store without a
    codec is refused (the upload call is mocked).
*   **`tests/test_online_imports.py`** (Modify): add `satfinder.app.runtime`
    and `satfinder.deploy` to the online modules checked.
*   **`tests/features/test_default_store.py`** (Create, option 2 only): on a
    synthetic codec store, `make_default_store` copies the `data` payload,
    gives the same schema id, byte-identical codec files, identical
    `block_dots` on the copied blocks and no other blocks (including a block
    id that shares a prefix), and refuses an empty block list.

Script tests import from `scripts/`: `pyproject.toml` gains
`pythonpath = ["scripts"]` under `[tool.pytest.ini_options]`, and
`tests/scripts/__init__.py` is created.

**Testable outcome Phase 7a:** the image builds from a clean checkout (plus
`make default-store` with option 2); the tests above pass; the trial numbers
and the startup decision are in `docs/space.md`. → `/review-core 7a` (online
runtime).

### Phase 5 — Imagery refresh (summer flight)

**Step 5.0 — Review manifest.**

#### 21. `.pi/review/core.md` (Modify, Phase 5 rows)

*   **Type / Scope**: Review manifest.
*   **Proposed Changes**, before the code changes:
    *   Extend the existing `eval/datasets.py` row with the visibility filter,
        and add `eval/visibility.py` and `eval/fmzk.py`.
    *   Add a **Fit exclusion and bench harness** row: `eval/bench.py`,
        `features/compress.py` `fit_provenance`, `scripts/fit_center.py`,
        `scripts/compress_store.py`.
    *   Update the stale "Persistence v1→v3" row to the current version.

**Step 5.1 — Pilot build of both years.** Commands, per layer `L` in `lb2022`,
`lb2023`, in this order:

1.  `make data REGION=vienna_pilot_inner_L` and `make extract
    REGION=vienna_pilot_inner_L`;
2.  `make pool-visibility LAYER=L AREAS=pilot` (fetches the FMZK layer itself
    if the raw cache is missing; item 22);
3.  `make eval-data EVAL_CONFIG=vienna_L AREAS=pilot SOURCE=$(make -s raw-id
    REGION=vienna_pilot_inner_L)`;
4.  `fit_center.py --source <raw id> --exclude-eval pilot --eval-config
    vienna_L`;
5.  the notebook (item 28).

#### 22. `src/satfinder/eval/fmzk.py`, `src/satfinder/eval/visibility.py` and `scripts/mark_visible_pools.py` (Create)

*   **Type / Scope**: Offline module plus thin CLI (core: evaluation set).
*   **Proposed Changes**:
    *   **Module:** moves `fetch`, `polygons` and `building_overlap` out of
        `scripts/build_eval_dataset.py` into `src/satfinder/eval/fmzk.py`
        (both scripts import them from there), and adds
        `eval/visibility.py` with `blue_share(polygon, tiles, s_min, v_min)`
        and `mark(area, layer, ...)`.
    *   **CLI:** `mark_visible_pools.py --layer L --areas a b c d [--s-min
        0.25] [--v-min 0.35] [--share-min 0.30]`.
    *   **Input:** the raw FMZK cache `<data>/eval/raw/<area>/FMZKGEWOGD.geojson`;
        if missing, it calls `fmzk.fetch` itself, so it never needs a raw
        feature store. Filtered to `Schwimmbecken` with `polygons()` and the
        indoor-pool rule (`building_overlap`).
    *   **Pixels:** all pixels inside each polygon (the interior, not the
        boundary ring), at z18, read from `tile_root(layer)`.
    *   **Blue:** hue 155–220°, saturation ≥ `s_min`, value ≥ `v_min` (HSV in
        0–1). The defaults 0.25 and 0.35 are a starting point; the notebook
        (item 28) checks them against the eye check and the author may adjust
        them.
    *   **Key:** the FMZK feature id `FMZK_ID`, which the builder also writes
        into its features (item 26).
    *   **Output:** `<data>/eval/<layer>/<area>/pool_visibility.geojson` with
        every pool, its `FMZK_ID`, its `blue_share` and `visible = blue_share
        >= share_min`, plus `pool_visibility.meta.json` (`layer`, `hue`,
        `s_min`, `v_min`, `share_min`, `script_version`). The name differs
        from the category name, because the builder writes
        `<category>.geojson` into the same directory
        (`build_eval_dataset.py:164`).
    *   Why: pools are the lead example, and only 178 of 400 labelled pools
        look like water even in `lb2022` (brief §4).

#### 23. `configs/regions/vienna_pilot_inner_lb2022.yaml` and `..._lb2023.yaml` (Create)

*   **Type / Scope**: Region configs.
*   **Proposed Changes**: Copies of `vienna_pilot_inner.yaml` with `name`,
    `url_template` (`.../wmts/<L>/farbe/google3857/{z}/{y}/{x}.jpeg`) and
    `layer: <L>`. Same bbox, zoom and attribution. Why: a new layer is a new
    source; editing the old file would change the meaning of existing stores.

#### 24. `src/satfinder/eval/datasets.py` (Modify)

*   **Type / Scope**: Python module (core: evaluation set).
*   **Proposed Changes**:
    *   `CategorySpec` may name a `filter_file` (relative to the area
        directory) and a `filter_property` (default `"visible"`).
    *   `EvalConfig` gains an optional top-level `imagery_layer:` (the name
        `layer` is taken by `CategorySpec.layer`, the FMZK WFS layer).
    *   `default_eval_path(name, imagery_layer=None)` returns
        `<data>/eval/<imagery_layer>/<name>/eval.npz` when a layer is given,
        else the current path. Callers that pass it through: `eval/bench.py`
        (`make_harness`), `scripts/fit_center.py`, `scripts/compress_store.py`;
        `scripts/bench_system.py` and `scripts/positional_basis.py` keep the
        `lb2024` default.

#### 25. `configs/eval/vienna_lb2022.yaml` and `configs/eval/vienna_lb2023.yaml` (Create)

*   **Type / Scope**: Eval config.
*   **Proposed Changes**: Same areas, thresholds and split as
    `configs/eval/vienna.yaml`; `imagery_layer: <L>`; a new category
    `swimming_pool_visible` (FMZK layer `FMZKGEWOGD`, classes
    `["Schwimmbecken"]`, `kind: object`, `drop_indoor: true`,
    `filter_file: pool_visibility.geojson`, `evaluate: true`).
    `swimming_pool` stays `evaluate: false`. Why: the eval labels depend on the
    layer through the visibility filter; `vienna.yaml` stays as the `lb2024`
    record.

#### 26. `scripts/build_eval_dataset.py` (Modify)

*   **Type / Scope**: Offline script (core: evaluation set).
*   **Proposed Changes**:
    *   Imports `fetch`, `polygons` and `building_overlap` from
        `satfinder.eval.fmzk` (item 22).
    *   For a category with a `filter_file`: in `build_area`, check that the
        filter meta file's `layer` equals the config's `imagery_layer` (error
        otherwise); keep only features whose `filter_property` is true as
        positives; mark the others as ignored (`-1`), not negative; and leave
        them out of `objects[cat]`, so they never become query seeds. Features
        are matched by `FMZK_ID`. Why: a covered pool is still a pool;
        counting it as a negative would punish correct hits.
    *   Keep `FMZK_ID` in each written feature's properties. Write the layer
        into each area's `meta.json`.
    *   Output goes to `<data>/eval/<imagery_layer>/<area>/` when the config has
        an `imagery_layer`, so `lb2024` eval sets are not overwritten.
    *   New `--source <schema_id>` picks the raw store instead of the newest
        one by file age (same flag name as `fit_center.py` and
        `compress_store.py`).

#### 27. `src/satfinder/eval/bench.py`, `scripts/bench_retrieval.py`, `scripts/bench_classification.py` (Modify)

*   **Type / Scope**: Python module and benchmark scripts (core: codec fit
    leakage, bench harness).
*   **Proposed Changes**:
    *   `blocks_outside_test(raw, es)` accepts a sequence of `EvalSet`s and
        returns blocks that overlap none of their test areas (union). The
        single-set call keeps working. Why: centre and codec must be fitted
        outside all four test areas.
    *   `make_harness(eval_name, *, eval_config, source)` opens the raw store
        named by `source` instead of always picking the newest one
        (`raw_store_dir()`).
    *   Both scripts gain `--eval-config`, `--source <raw schema id>` and
        `--areas` (loop over areas, one result row per area). The variant is
        given with the existing `--variants pca256_int8` and resolved with
        `find_variant_dir`; `load_variants(..., build=False)` makes a missing
        variant an error instead of building one.
    *   Both gain a `--metric p10-candidates` output: per query, run the app's
        proposal step (`proposals/nms.py`) on the test-grid scores, take the
        top 10 candidates, and count a hit when a candidate overlaps an object
        of the category. Seeds come from the train split, as today, so the
        seed object is never ranked. The output reports per area the median
        over seeds and the pass flag (median ≥ 0.7).
    *   `bench_retrieval` uses the existing `--n-objects 1` for one-click
        queries; `bench_classification` uses the existing `--ns 2` for 2 Like +
        2 Not.

#### 28. `notebooks/pilot_year_choice.ipynb` (Create)

*   **Type / Scope**: Notebook.
*   **Proposed Changes**: For the pilot area in both layers:
    *   a table "visible pools per setting": counts at `share_min` 0.30 and
        0.50, and at two other `s_min` / `v_min` settings;
    *   a contact sheet of 16 visible and 16 not-visible pools per layer at
        256 px each (the brief's sheet was too small), to check the defaults
        by eye;
    *   a table "retrieval per layer": one-click P@10 (G1 rule) and
        trained-finder AP at n = 20 on `swimming_pool_visible`, `water_body`
        and `sport_field` (via `bench_retrieval.py` / `bench_classification.py`
        with `--eval pilot --eval-config vienna_<L> --source <raw id>`).

    Why: the year decision needs retrieval numbers, not only colour counts.

#### 29. `docs/imagery_refresh.md` (Create)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**: Records the pilot results, the colour limits used,
    the chosen year (Q1) with the reason, the freeze record (step 5.3: raw
    store id, deploy store id, fit blocks hash, excluded areas, date) and the
    pool-gate result (step 5.5). Why: every later number refers to this store;
    the reason for the year must survive the session.

**Testable outcome 5.1:** both pilot stores built; the notebook shows the
comparison; the author records the year and the colour limits in
`docs/imagery_refresh.md`.

**Step 5.2 — Full build of the chosen year.** Commands, in this order:

1.  `make data-vienna BUILD_REGION=vienna_full_<layer>`;
2.  `make build-vienna BUILD_REGION=vienna_full_<layer> EVAL_CONFIG=vienna_<layer>`
    (extract → `fit_center.py --exclude-eval all` → `compress_store.py
    $(DEPLOY_CODEC) --exclude-eval all`, with `--source` from `raw-id`).

#### 30. `configs/regions/vienna_full_<layer>.yaml` (Create)

*   **Type / Scope**: Region config.
*   **Proposed Changes**: Copy of `vienna_full.yaml` for the chosen layer.
    `vienna_full.yaml` (`lb2024`) stays.

#### 31. `scripts/fit_center.py`, `scripts/compress_store.py`, `src/satfinder/features/compress.py` (Modify)

*   **Type / Scope**: Offline scripts and module (core: fit exclusion).
*   **Proposed Changes**:
    *   `--exclude-eval` takes a list of areas; the value `all` means every
        area of `--eval-config`. The default becomes `all` with
        `--eval-config vienna`. Both pass the list to `blocks_outside_test`.
        The raw store is pinned with the existing `--source`.
    *   `fit_provenance(raw, k, seed, blocks, excluded_areas=None)` records a
        separate `fit["excluded_areas"]` key. Callers: `compress.py:111`,
        `scripts/fit_center.py:195`, `eval/bench.py:100`. The key is compared
        only when both sides have it. The `fit_blocks_sha1` check
        (`compress.py:127`) stays, so the existing `lb2024` store is reused as
        long as it is not rebuilt with a different exclusion; a rebuild with
        `--exclude-eval all` is a new fit and needs `--remove`.

#### 32. `Makefile` (Modify, imagery targets)

*   **Type / Scope**: Build configuration.
*   **Proposed Changes**:
    *   `BUILD_REGION ?= vienna_full`, used by `data-vienna` and
        `build-vienna` instead of the hard-coded `vienna_full`. `EVAL_CONFIG
        ?= vienna`.
    *   `raw-id REGION=...` prints the raw schema id of a region (a small
        `python -c` call to `FeatureSchema`), so targets can pass `--source`.
    *   `build-vienna` runs extract → `fit_center.py --exclude-eval all` →
        `compress_store.py $(DEPLOY_CODEC) --exclude-eval all` (today it uses
        `--exclude-eval pilot`). The deploy codec is read from the existing
        `codec:` key.
    *   New `pilot-years` runs commands 1–4 of step 5.1 for both pilot
        regions.
    *   New `pool-visibility LAYER=... AREAS=... [S_MIN= V_MIN= SHARE_MIN=]`
        calls `mark_visible_pools.py`.
    *   `eval-data` takes `EVAL_CONFIG`, `AREAS` and `SOURCE`.

#### 33. Phase 5 tests

*   **`tests/eval/test_datasets.py`** (Modify): filtered category: invisible
    features become `-1`, visible ones positive, matched by `FMZK_ID`, and
    invisible ones are not in `objects`; layer mismatch between filter meta
    and config → error; `default_eval_path` with and without a layer;
    `blocks_outside_test` with two eval sets excludes the union.
*   **`tests/eval/test_bench.py`** (Create): candidate P@10 on the synthetic
    world (`tests/app/world.py`); the median and pass flag per area;
    `make_harness` with an explicit `source` ignores newer stores; a missing
    variant is an error with `build=False`.
*   **`tests/eval/test_visibility.py`** (Create): on a synthetic tile with one
    blue and one grey polygon, only the blue one is visible; a polygon whose
    interior is blue but whose ring is grey counts as visible.
    `building_overlap` is stubbed (no network).
*   **`tests/test_smoke.py`** (Modify): each region file's `layer` matches the
    layer in its `url_template`. The check at `tests/test_smoke.py:31` (every
    `vienna*` region is `lb2024`) is relaxed to allow `lb2022` and `lb2023`.
    The new pilot and full region files load.
*   **Fit provenance** (`tests/features/test_codec_store.py`, Modify, next to
    the test at line 185): a store without `excluded_areas` is still reused; a
    store with different `excluded_areas` is refused.

**Step 5.3 — Freeze.** After 5.2, write the freeze record into
`docs/imagery_refresh.md` only. `deploy.yaml` switches to the summer store in
7b.1, so 7a's `lb2024` settings stay valid until then.

**Step 5.4 — Evaluation rebuild.** `make pool-visibility LAYER=<layer>
AREAS="pilot donaustadt favoriten penzing"` with the `S_MIN`, `V_MIN` and
`SHARE_MIN` recorded in `docs/imagery_refresh.md`, then `make eval-data
EVAL_CONFIG=vienna_<layer> SOURCE=<raw id>`. No code changes.

**Step 5.5 — Pool gate.** On the frozen store, for `swimming_pool_visible` in
all four areas, 20 seeds per area:

*   `bench_retrieval.py --eval-config vienna_<layer> --source <raw id>
    --variants pca256_int8 --areas pilot donaustadt favoriten penzing
    --n-objects 1 --metric p10-candidates --seeds 20`: the G1 one-click
    criterion.
*   `bench_classification.py` with the same flags and `--ns 2`: the G1
    trained-finder fallback.

Record both in `docs/imagery_refresh.md`. If one-click fails but the trained
finder passes, the one-click criterion is dropped from G1 (Q3), and the change
is recorded in `docs/imagery_refresh.md` and in G1. If both fail, the lead
example changes (Q2) and the gate is re-run for the new category.

**Testable outcome Phase 5:** freeze record in `docs/imagery_refresh.md`;
centre and codec fit provenance list all four areas as excluded; eval sets for
the new layer build; pool gate recorded; the tests above pass. →
`/review-core 5` (fit exclusion, bench harness, eval filter).

### Phase 6 — Classes and plain-language viewer

Builds on Phase 7a's `StoreHolder` and `create_app` signature.

**Step 6.0 — Review manifest.**

#### 34. `.pi/review/core.md` (Modify, Phase 6 rows)

*   **Type / Scope**: Review manifest.
*   **Proposed Changes**, before the code changes:
    *   Extend the **Online runtime** row (step 7a.0) with
        `app/search_gate.py` (single worker, superseded-job skip),
        `app/presets.py` and `app/session_service.py` (`discover` with a given
        scorer).
    *   Add a **Compatibility rule** row: `annotations/sessions.py`
        `check_compatibility`.

**Step 6.1 — Session rule.**

#### 35. `src/satfinder/annotations/sessions.py` (Modify)

*   **Type / Scope**: Python module (core: compatibility rule).
*   **Proposed Changes**: New `SessionMismatchError(ValueError)` in this
    module, and `check_compatibility(session, schema) -> tuple[Session,
    Status]`, where `Status = Literal["ok", "reanchored"]`:
    *   zoom differs → raises `SessionMismatchError` with both zooms (it never
        returns a refusal);
    *   `schema_id` differs → `reanchored`: `iterations` cleared, `schema_id`
        set to the served store;
    *   otherwise → `ok`.

    The export format stays at version 1; `import_session` is unchanged.

**Step 6.2 — Search gate, presets and API (online runtime).**

#### 36. `src/satfinder/app/session_service.py` (Modify)

*   **Type / Scope**: Python module (core: candidate loop).
*   **Proposed Changes**: `discover(..., scorer=None)`: when a trained
    retriever is given, it is used and training is skipped
    (`session_service.py:122-123` trains today in every call). `compare`
    takes the same argument for its trained-finder side. Why: presets must not
    train on request, and auto-search must not train once in `/api/discover`
    and again in `/api/heat/query`.

#### 37. `src/satfinder/app/search_gate.py` (Create, or extend item 17)

*   **Type / Scope**: Python module (online, core: online runtime).
*   **Proposed Changes**:
    *   `SearchGate` holds a single-thread `ThreadPoolExecutor` and
        `latest: dict[str, int]` (client id → newest seq).
    *   `async run(client_id, seq, fn)`: records `latest[client_id] = seq`,
        then awaits `loop.run_in_executor(executor, job)`, where `job` is the
        wrapper that runs `fn`. When `job` starts and `latest[client_id] >
        seq`, it returns `Superseded` without calling `fn`. A `client_id` of
        `None` is never skipped. Entries of `latest` older than 10 minutes are
        pruned when a job starts.
    *   `exclusive()` as in item 17 (option 2 only).

#### 38. `src/satfinder/app/presets.py` (Create)

*   **Type / Scope**: Python module (online).
*   **Proposed Changes**:
    *   `PresetRegistry.load(dir, names)` reads `configs/presets/<name>.json`
        (version 1 sessions with an extra `showcase: {box, caption}`). It
        needs no store. An empty `names` list gives an empty registry.
    *   `on_ready(variant)` (the Loader hook of item 4; with option 2 also
        called at boot on the default store) applies `check_compatibility`
        to each preset against the variant's schema: a zoom mismatch drops
        that preset and logs it (the app keeps running; `/api/info` lists only
        the trained presets); a different `schema_id` is re-anchored. It then
        trains each preset with `train_logistic` and keeps the classifiers in
        its own map `{(variant name, preset name): retriever}`, outside the
        8-entry `Variant.clf_cache`, so visitor classes never evict them.
    *   `discover(name, variant)` calls `session_service.discover(...,
        scorer=<preset retriever>)`.

#### 39. `src/satfinder/app/api.py` (Modify, second part)

*   **Type / Scope**: FastAPI app.
*   **Proposed Changes**:
    *   `create_app` also takes a `SearchGate`, a `PresetRegistry` and
        `max_overlay_k` (all optional; tests and the old-style callers get a
        default gate, an empty registry and `MAX_K`).
    *   **Request fields:** `DiscoverRequest` (also used by `/api/compare`),
        `HeatQueryRequest`, `TopKRequest`, the `/api/heatmap` request and the
        preset discover request gain `client_id: str | None = None` and `seq:
        int = 0`.
    *   **Gated endpoints:** `/api/discover`, `/api/compare`, `/api/topk`,
        `/api/heatmap`, `POST /api/presets/{name}/discover` and the classifier
        part of `/api/heat/query` become `async def` and `await gate.run(...)`.
        A skipped job answers 200 with `{"superseded": true}`.
    *   **One training per label set:** `/api/discover` and `/api/compare` get
        the trained finder from `v.classifier(...)` and pass it as `scorer`, so
        the following `/api/heat/query` hits the same cache entry.
    *   **Limits:** request bodies above 1 MB answer 413; more than 200 labels
        per request or session, a label box larger than 4 × 4 blocks, or an
        import list of more than 50 sessions answer 422.
    *   **`/api/info`:** adds `presets` (name, caption, showcase box) and
        `max_overlay_k`.
    *   **`GET /api/presets` and `POST /api/presets/{name}/discover`.** The
        discover response carries `candidates`, `n_candidates` and `ms` (the
        server time of the round), which the showcase prints as "N similar
        spots, T s".
    *   **`POST /api/sessions/check`:** body is a session; returns `{status,
        session}`, or 409 with the refusal message on a zoom mismatch. It
        exists with and without SQLite (today the session endpoints exist only
        with SQLite).
    *   **Heat tiles** stay outside the gate, capped by `max_overlay_k`.

#### 40. `configs/presets/pools.json` (Create in 7b.1)

*   **Type / Scope**: Preset class (session export + `showcase`).
*   **Proposed Changes**: Labels made by the author on the frozen store,
    exported from the viewer, then checked by `scripts/make_preset.py` in step
    7b.1. Until then `deploy.yaml` has `presets: []`, and Phase 6 tests use a
    synthetic preset written by the test fixture. If the pool gate changes the
    lead example, the file is named after the new class.

#### 41. `scripts/make_preset.py` (Create)

*   **Type / Scope**: Offline script.
*   **Proposed Changes**:
    *   Input: an exported session, a name, a caption, a showcase box, a
        `--category` (default `swimming_pool`, the FMZK pool category), and
        `--labels <geojson>` (default: the category's file in the eval area
        that contains the showcase box; tests pass their own).
    *   Validates: `check_compatibility` returns `ok` on the frozen store; at
        least 2 Like and 2 Not labels; the showcase box lies inside one of the
        four eval areas (`pilot`, `donaustadt`, `favoriten`, `penzing`); with
        option 2, the box and every label lie inside `default_blocks`.
    *   Trains the preset, runs the showcase discovery, and counts the first 12
        gallery cards that lie inside that eval area; at least 8 of them must
        overlap a polygon of the labels file (G1 showcase accuracy). With
        option 2 it runs this check on the default store and on the full
        store. It exits non-zero on any failure, and writes
        `configs/presets/<name>.json` otherwise.

**Step 6.3 — Viewer.**

#### 42. `static/v2/index.html` (Modify)

*   **Type / Scope**: Viewer (HTML + JS, single file).
*   **Proposed Changes**:
    *   **Wording:** "Like this / Not this", "Find similar", "Quick match",
        "Trained finder". The help line becomes "Click to add an example. Use
        the Like / Not toggle to choose its label. Alt-drag draws a box."
    *   **Like/Not toggle** next to the map; Shift still flips it for one click.
        Alt-drag stays for boxes.
    *   **Auto-search:** 300 ms after the last label change, `/api/discover`
        starts, then `/api/heat/query` after the gallery arrives. A per-tab
        `client_id` (random, kept in `sessionStorage`) and an increasing `seq`
        go with each request. `{"superseded": true}` answers are ignored.
    *   **Status line:** shows the method in use and what is still needed for
        the trained finder (for example "Quick match — add 1 more Like and 2
        Not to train a finder"), and "Waiting for another search…" while a
        request has been pending longer than 1.5 s.
    *   **Raw scores hidden** in cards and status; an overlay legend (low → high
        similarity, or probability for the trained finder). Below the zoom of
        `max_overlay_k` the overlay is hidden and the legend says "Zoom in to
        see the overlay".
    *   **"Advanced" `<details>` panel** for every `SessionParams` control,
        selection mode and the compare view.
    *   **Out-of-area click:** checked against `blocks_px` in the browser. It
        shows "This part of Vienna is still loading" during `default` /
        `loading`, and "Outside the searchable area" otherwise. No request is
        sent.
    *   **Load status:** polls `/api/health` every 2 s until `ready`, `full` or
        `degraded`. During `starting` it shows "Waking up… (n %)"; with option
        2 it shows the progress, then "All of Vienna loaded" once. On each
        phase change it re-fetches `/api/info`, redraws the loaded-area
        outline, and re-registers the overlay.
    *   **Showcase button** "Try it: find pools" (caption from the preset). It
        flies to the showcase box, calls `/api/presets/{name}/discover`, shows
        the gallery, then the overlay, and prints "N similar spots, T s" from
        `n_candidates` and `ms`. "Use as starting point" copies the preset into
        a new class. Hidden when the registry is empty.
    *   **Stage 2 class list:** extend the existing session dropdown and its new
        and delete buttons (`index.html:93`, 265-271, 549-553) with rename and
        switch. Each class stores labels only. "Export all" and "Import" (one
        file or a list). Exports keep `version: 1`.
    *   **Session check:** every load from `localStorage` and every import goes
        through `/api/sessions/check`. `reanchored` shows "Labels from an older
        feature set; results recomputed"; a 409 shows the server message.
    *   **"Saved in this browser"** note next to the class list.
    *   **Desktop banner** as in Technical Plan §7.

#### 43. `scripts/e2e_ui.py` (Modify, second part: adapt the existing scenario)

*   **Type / Scope**: Browser test.
*   **Proposed Changes**: Adapt the existing scenario to item 42: open the
    "Advanced" panel before using `#find`, `#selection` and `#cmp`; match the
    new wording instead of `"classifier"`; wait for auto-search instead of
    counting manual iterations (`e2e_ui.py:61,84,110-131`). Skip the
    `/api/sessions/{sid}` assertion (`e2e_ui.py:164`) when `/api/info`
    reports `sessions_enabled: false`.

#### 44. Phase 6 tests

*   **`tests/annotations/test_store.py`** (Modify): `check_compatibility`:
    zoom change → `SessionMismatchError`; schema id change → `reanchored`
    with iterations cleared and `schema_id` updated; same → `ok`.
*   **`tests/app/test_session_service.py`** (Modify): `discover` with a given
    scorer does not train (`train_ms` absent) and returns the same candidates
    as training on the same labels.
*   **`tests/app/test_search_gate.py`** (Create, asyncio): one job at a time
    (no overlap of a recorded start/end); a superseded queued job is skipped
    and returns `Superseded` without calling `fn`; a running job finishes when
    a newer seq arrives; different clients never skip each other; `None`
    client ids are never skipped; old `latest` entries are pruned;
    `exclusive()` (option 2) waits for the running job, and a job queued
    behind it runs after the block is released.
*   **`tests/app/test_presets.py`** (Create): an empty registry loads; a preset
    with a different zoom is dropped at `on_ready` and the others still train;
    one with a different `schema_id` is re-anchored; `discover` returns
    candidates on the synthetic world without training; 9 visitor classes do
    not evict a preset classifier.
*   **`tests/app/test_api.py` and `tests/app/test_api_discover.py`** (Modify):
    `/api/info` has `phase`, `presets` and `max_overlay_k`; a superseded
    request answers `{"superseded": true}`; `/api/sessions/check` returns
    `ok`, `reanchored` and 409, with and without SQLite;
    `/api/presets/{name}/discover` returns `candidates`, `n_candidates` and
    `ms`; a body above 1 MB answers 413 and 201 labels answer 422;
    `/api/discover` followed by `/api/heat/query` with the same labels trains
    once; the old-style `create_app(store, ...)` call still works.
*   **`tests/scripts/test_make_preset.py`** (Create): on the synthetic world
    with an injected `--labels` file, a preset whose showcase finds the
    planted objects passes; one that does not exits non-zero; a showcase box
    outside the eval areas is refused.
*   **`tests/test_online_imports.py`** (Modify): add `satfinder.app.search_gate`
    and `satfinder.app.presets`.

**Testable outcome Phase 6:** the tests above pass; the adapted existing
scenario of `scripts/e2e_ui.py` (item 43) passes locally against the `lb2024`
store. → `/review-core 6` (compatibility rule, search gate, presets,
`discover` with a given scorer).

### Phase 7b — Public Space (after Phases 5, 6 and 7a)

*   **7b.1:** On the frozen store: set `store`, `region` and `presets` in
    `deploy.yaml` to the summer values. Choose the showcase box (Q2) in one of
    the four eval areas where pools are visible in the gallery. With option
    2, choose the default area around it and run `make default-store`. Label
    the preset in the viewer and run `scripts/make_preset.py` (G1 showcase
    accuracy).
*   **7b.2:** `make publish-store` (public Dataset, card with the Stadt Wien
    attribution and the DINOv3 credit), then pin the revision in
    `deploy.yaml`.
*   **7b.3:** `make space-push`, then `make e2e-space URL=<space> COLD=1` for 5
    cold starts and `bench_discover.py --url <space>` with one client and with
    `--concurrency 2 --tile-burst 50`. If option 1 misses the cold-start
    criterion, switch to option 2 (step 7a.4) and repeat. If every G1
    criterion passes, step 8 publishes the result; otherwise the misses go to
    the author (v2 stays on the Space either way since 2026-11-06).
    Record the numbers in `docs/space.md`.

#### 45. `scripts/e2e_ui.py` (Modify, third part: first-minute scenario)

*   **Type / Scope**: Browser test.
*   **Proposed Changes**:
    *   **New first-minute scenario:** open → showcase → click the centre of
        the first gallery card (a pool, by the showcase check) → mark one more
        card "Like this" and two "Not this" → assert that the status line
        names the trained finder.
    *   Each step is timed from page-ready. The run exits non-zero when the
        total is above 60 s, when (with `--cold`) the first search is answered
        more than 60 s after the first request, or when any assertion fails. It
        does not judge accuracy (G1).

### Phase 8 — README, plan and v1

#### 46. `README.md` (Modify)

*   **Type / Scope**: Documentation (rewrite).
*   **Proposed Changes**:
    *   Pitch, Space link, and a short GIF of the showcase.
    *   Offline/online diagram.
    *   **Results table**, each row with its command, store id and layer:
        centring gain, compression trade-off, quick match against
        trained finder (noting the unequal label counts), and the per-area
        spread.
    *   "What did not work" (positional debiasing).
    *   Known limits: desktop only, labels re-anchored across rebuilds, and
        the share of labelled pools visible in the chosen layer (from
        `docs/imagery_refresh.md`).
    *   Attribution (Stadt Wien, CC BY 4.0) and the DINOv3 credit with a link
        to the model and its licence; how to run locally.
    *   A note that the showcase area was chosen partly because pools in it
        are easy to see.

#### 47. `AGENTS.md` (Modify)

*   **Type / Scope**: Agent instructions.
*   **Proposed Changes**: Replace "Gradio UI (mounted on FastAPI)" with
    "FastAPI backend + custom OpenSeadragon viewer (`static/v2/`)". Name the
    summer layer, `configs/deploy.yaml` as the source of what is served, and
    the vendored HF skills.

#### 48. `.pi/plans/PLAN_IMPLEMENTATION.md` (Modify)

*   **Type / Scope**: Plan.
*   **Proposed Changes**:
    *   Fix the status line so it agrees with the progress list.
    *   Replace Phase 5 with Phases 5–8 from this design (steps and testable
        outcomes, linking to the design file).
    *   Mark decision 11 (`lb2024`) superseded by the summer-layer decision,
        and decision 16 (Graz) dropped for now.
    *   Sort the decision table numerically (13 before 14).
    *   Move the dated history (the "2026-11-04 findings", "B.8 follow-ups"
        and "(was)" notes) to the new history file.
    *   Mark Phase 4.2–4.4 as reduced to the README results table (item 46).

#### 49. `.pi/plans/PLAN_HISTORY.md` (Create)

*   **Type / Scope**: Plan history.
*   **Proposed Changes**: Receives the moved history verbatim, with dates.

#### 50. `docs/migration.md` (Modify)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**: Add a "v1 decision" section (Q5) with each v1
    feature and its v2 status, v2 against v1 on v1's own regions (one-click
    and trained finder on `vienna_central_v1` with the summer store), and the
    decision: merge, or archive with a pointer. The v1 repository actions (tag
    `v1-final` in the GitHub repo, README pointer; the Space's `v1-final` tag
    exists since step 7a.3) are
    done in that repository and listed here as a checklist.

### Verification Plan

*   **Build:** from a clean checkout (plus `make default-store` with option 2),
    `docker build -t satfinder-app .`, then `make docker`. With
    `SATFINDER_NO_DOWNLOAD=1` and a mounted store the app reaches `ready` (or
    `default`) without network access. From step 7b.1 on it also serves the
    showcase.
*   **Unit and API tests:** `make tests` (no GPU), plus `make tests-gpu` once
    per phase (v1 regression).
*   **Static analysis and linting:** `pre-commit run -a` (ruff, mypy as
    configured).
*   **Coverage:** no new global threshold. `runtime.py`, `search_gate.py`,
    `presets.py`, `deploy.py` and `check_compatibility` have a test for each
    case listed in items 20 and 44.
*   **Local end to end:** `make serve`, then `uvx --from playwright python
    scripts/e2e_ui.py` (existing scenario from Phase 6, first-minute scenario
    from step 7b.1; exit code 0).
*   **Accuracy (G1, offline):** the pool gate numbers from step 5.5 and the
    `make_preset.py` showcase check from step 7b.1, both in
    `docs/imagery_refresh.md`.
*   **Space (G1 timing gate):** as step 7b.3:
    *   `make e2e-space URL=<space> COLD=1`, 5 times after the Space has slept:
        each run under 60 s from page-ready, and the first search answered
        within 60 s of the first request; with option 2, `full` within 5 min
        (from `/api/health` timings).
    *   `bench_discover.py --url <space>`: with one client, search p95 end to
        end under 1.5 s; with `--concurrency 2 --tile-burst 50`, search p95
        under 3 s per client and busy tile p95 at most 100 ms above idle tile
        p95. With option 2, the same run during `loading` is recorded, not
        gated.
*   **Core review:** `/review-core 7a`, `/review-core 5` and `/review-core 6`
    in fresh sessions before Phase 7b.

### Deferred review items

The final review round (`docs/egm/implementation_readiness_report_r2.md`,
`docs/egm/critic_report_r2.md`, 2026-11-06) left these items open. They were accepted
for now, and each is fixed when its phase starts:

*   **Phase 7a:** the exact progress-poll interval and the trial's peak-RSS
    method.
*   **Phase 5:** the notebook's two extra `s_min` / `v_min` settings.
*   **Phase 6:** the UI strings, quoted once in one place (Nit N5); the hook
    and "job" names (N6); and the remaining wording nits N1–N4, N8 and N13 of
    the readiness report and Nits 1–14 of the critic report that this revision
    did not already fix.
*   **Phase 7b:** whether `/api/heatmap` is removed from the Space build
    instead of being gated (N11).

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
