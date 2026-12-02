# sat-finder v2: Finish and Publish the Demo

*   **Author:** Marco Willi
*   **Status:** Draft
*   **Date:** 2026-11-06

--------------------------------------------------------------------------------

## Overview

sat-finder v2 finds structures in Vienna orthophotos. A user clicks an example,
such as a swimming pool, and the app ranks similar places across the whole
city. Each 16 px patch of the imagery has a precomputed DINOv3-SAT embedding.
Search compares those embeddings by cosine similarity. A small logistic
regression is trained on the user's "like this" and "not this" labels. No
neural network runs at serving time.

Locally, the work is done up to Milestone 2 in
[`.pi/plans/PLAN_IMPLEMENTATION.md`](.pi/plans/PLAN_IMPLEMENTATION.md). All of
Vienna is searchable from a 2.79 GB compressed store (`pca256_int8`). One search
round takes 0.7–1.1 s on 2 pinned cores, and the classifier retrains in under a
second.

This design covers the remaining work to turn that local app into a public demo
on a free Hugging Face Space:

1.  Move the Vienna imagery to a summer flight, so pools show as water.
2.  Make the first minute on the Space work for a visitor who does not know the
    tool.
3.  Let a visitor train and keep a named class.
4.  Write a README that reports the results, including what did not work.
5.  Decide whether v2 replaces v1 (`marco-willi/sat-finder`).

Its source is the concepts brief of 2026-11-05
([`concepts_brief.md`](concepts_brief.md)). It replaces the Phase 5 plan in
`PLAN_IMPLEMENTATION.md`, which shipped v1's two small regions instead of all of
Vienna.

## The Problem

The app works for its author on a local machine with a preloaded store. Four
things stop it from working as a public demo.

**The first minute fails.** A free Space sleeps when idle, so the visitor is
often the one who wakes it. A wake-up boots the container, downloads the 2.8 GB
store again (free Space disk does not survive restarts) and preloads it into
memory. Preloading alone took 35–44 s locally. The visitor then sees a blank map
next to a panel of tuning controls. A click outside the dashed area returns a
red error. The first click also uses the weakest method: plain similarity
reached a water AP of 0.21 (0.32 with centring), against 0.81 for the
classifier at 20 labels.

**The most intuitive example is not in the imagery.** The current layer
`lb2024` was flown in early spring. Most pools are covered or empty. In a
colour check on 400 labelled pools, 71 looked like water in `lb2024`, against
178 in `lb2022` and 166 in `lb2023`. Switching layers reruns extraction,
centring, codec fitting, evaluation and benchmarks. Every number measured so
far is on spring imagery.

**The container does not build or fetch its data.** The Dockerfile installs a
dependency group `app` that `pyproject.toml` does not define. Nothing downloads
the store at startup. The app serves the newest store directory it finds and
does not read `configs/deploy.yaml`, so a rebuild can change what the demo
serves without anyone choosing it. (These three claims come from the brief and
are checked against the code in the Technical Plan.)

**Two visitors at once slow each other down.** Searches and overlay-tile
requests share one thread pool and compete for 2 cores. One measured case took
2.3 s instead of about 1 s.

Without a working demo, the project cannot be shown to the intended audience:
a recruiter who will spend about a minute on it.

## Goals

The Space is published only when every criterion in G1 passes on the real
hardware. G2–G6 are the work needed to get there and to explain the result.

*   **G1. A public free Space (CPU Basic, 2 vCPU, 16 GB RAM) that meets these
    acceptance criteria:**
    *   **Accurate first result:** after the showcase search or one click on a
        pool, at least 7 of the top 10 results are pools in at least 3 of the 4
        evaluation areas (`pilot`, `donaustadt`, `favoriten`, `penzing`). For
        the showcase, at least 8 of the first 12 gallery cards are correct.
    *   **Search time:** p95 of one search round below 1.5 s on CPU Basic.
    *   **Map:** base map and overlay tile requests never wait behind a search.
    *   **Cold start:** the default area is usable within 60 s of a wake-up;
        the full city within 5 min.
    *   **Recruiter path:** a scripted run (open → click → results → label →
        train) finishes in under 60 s. This run is the pass/fail check for
        publishing.
*   **G2. Vienna rebuilt on a summer flight** (`lb2022` or `lb2023`, chosen
    after a pilot build of both), with the codec and centre fitted outside all
    four test areas and then frozen. The pool evaluation labels carry a
    "visible in this flight" flag.
*   **G3. A first screen a non-expert understands without reading:** a
    one-button showcase with pre-trained preset classes, plain labels ("Like
    this / Not this", "Find similar"), tuning controls under "Advanced", and a
    hint instead of an error for clicks outside the loaded area.
*   **G4. Classes that can be named, trained and kept**, in two stages: first
    one active class plus read-only presets; then several named classes with
    saved weights. **Both stages are required before publishing.** Labels stay
    the source of a class; saved weights are a cache that is used only when it
    matches the served store and is otherwise rebuilt from the labels.
    Sessions stay in the browser with export and import, and the page says
    that "saved" means "saved in this browser".
*   **G5. A README for a two-minute technical read:** pitch, Space link,
    offline/online diagram, results table (centring gain, compression
    trade-off, quick match against classifier, spread across areas), the
    debiasing negative result, known limits, and one command per reported
    number.
*   **G6. A recorded decision on v1:** merge into v2 or archive with a pointer,
    using the criteria in the brief (v2 matches or beats v1 on v1's regions and
    covers every v1 feature in `docs/migration.md`).

## Non-Goals

*   **Graz and moving a trained class between cities.** Dropped on 2026-11-05.
    It needs a shared codec, a saved-classifier format tied to that codec, a
    Graz extraction and masking of the "2024" stamp in basemap.at tiles.
*   **Paid Space hardware or persistent storage.**
*   **Positional (INSID3-style) debiasing in the demo.** Measured AP change
    ≤ 0.005; it is reported in the README only.
*   **A switch between codecs or feature variants in the demo.** Only
    `pca256_int8` ships. The local multi-store support stays but is not exposed
    on the Space.
*   **Stride-8 extraction and higher-resolution inference** (deferred steps 3.3
    and 3.4).
*   **The full evaluation grid** (retriever × variant × codec × selection) from
    Phase 4. Only the numbers the README reports are produced.
*   **Server-side accounts or shared storage of classes.**
*   **Neural-network inference on the Space.**
*   **A blog post.**

## Open Questions

*   **Q1. `lb2022` or `lb2023`?** Settled by the pilot build of both: visible
    pools by eye, one-click retrieval on visible pools, and image quality
    (`lb2023` looks darker with longer shadows).
*   **Q2. Which default area, and which lead example?** The default area ships
    inside the image and should be tens of MB. It is chosen partly for how
    well it shows off, and the README says so. Pools lead unless they fail the
    visibility gate; red cars have no ground truth and are smaller than one
    patch.
*   **Q6. Is the G1 accuracy criterion reachable with one click?** Plain
    similarity reached an AP of 0.21–0.32 on water. "7 of the top 10 are
    pools" after a single click may hold only for the showcase, which uses a
    pre-trained class. If the one-click part of the criterion fails on the
    summer imagery, the criterion is either limited to the showcase or the
    lead example changes.
*   **Q7. What are the real free-Space limits?** Disk size, download speed from
    an HF Dataset and wake-up time are not measured. The 60 s and 5 min
    cold-start targets depend on them. They are measured in the first Space
    trial on the current `lb2024` store.

## Critical User Journeys (CUJs)

### CUJ 1: Recruiter wakes the Space and runs the showcase

*   **Given**: The Space is asleep. The visitor opens the link on a desktop
    browser.
*   **When**: The page loads and the visitor presses "Try it: find pools".
*   **Then**: Within 60 s of the wake-up the map shows the default area. The
    button flies to a known pool, runs the preset class, and shows a count and
    time (for example "312 similar spots, 0.8 s"). At least 8 of the first 12
    gallery cards are pools.

### CUJ 2: Recruiter tries their own example

*   **Given**: The default area is loaded. The rest of Vienna may still be
    downloading.
*   **When**: The visitor clicks an object, then marks two results "Like this"
    and two "Not this".
*   **Then**: Each label starts a new search on its own; a newer label cancels
    the older search. After the fourth label the app switches from quick match
    to the trained finder and returns new results in under 1.5 s (p95). A click outside the loaded area
    shows a hint, not an error. The map keeps panning while the search runs.

### CUJ 3: Two visitors at the same time

*   **Given**: One visitor's search is running.
*   **When**: A second visitor pans the map and starts a search.
*   **Then**: Both maps keep loading tiles. The second search waits behind the
    first, or gets a "busy, retry" answer, and the UI shows that it is queued.
    A new click from the same visitor cancels their older search.

### CUJ 4: Visitor keeps a class

*   **Given**: The visitor has trained a class named "pools".
*   **When**: They close the tab and reopen the Space later in the same
    browser, or export the session and import it elsewhere.
*   **Then**: The class and its labels come back and give the same results on
    the same store. A session from a store with a different geometry (zoom,
    patch size, block size) is refused with a clear message. A session from a
    store with the same geometry but a different schema id (for example built
    before the summer rebuild) keeps its labels; stored results are dropped
    and recomputed, and the page says so.

### CUJ 5: Technical reader checks the claims

*   **Given**: A reader opens the GitHub README.
*   **When**: They read the results table and pick one number.
*   **Then**: The README gives one command that reproduces that number, tagged
    with the store and imagery layer it was measured on.

### CUJ 6: Author rebuilds on a new imagery layer

*   **Given**: The pilot builds of `lb2022` and `lb2023` exist and one year is
    chosen.
*   **When**: The author runs the rebuild in the fixed order (download →
    extract → centre → codec fit → freeze → compress → eval → benchmarks).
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
  ▼                                                  ├─ default store (subset, ~50 MB)
raw fp16 store (23 GB, local only)                   └─ presets/*.json (labels)
  │ fit_center.py   ── fitted outside all 4 test areas        │
  │ compress_store.py pca256_int8 ── same rule                │ startup
  ▼          (FREEZE: codec + centre fixed from here)         ▼
deploy store (~2.8 GB) ─┬─ make_default_store.py ──►   serve default store ──► visitor
                        │                                     │
                        └─ publish_store.py ──► HF Dataset ───┤ background thread:
                             (pinned revision)                │ download → open → preload
                                                              ▼
                                                       swap to full store (one step)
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
    four** test areas. Today `--exclude-eval` takes one area; it becomes a
    list. This also removes the leakage caveat from step 4.1.
3.  **Freeze.** From here on the deploy store's schema id and codec fit are
    fixed and written into `configs/deploy.yaml`. Presets, the default store,
    the benchmarks and the README numbers are all produced from this one
    store. A later refit means a new store id and redoing everything after the
    freeze. The `fit` provenance check in `compress_store.py` already refuses
    silent reuse of a different fit.
4.  **Evaluation rebuild** on the new raw store (`make eval-data`), plus a
    **pool-visibility label**: a script marks each FMZK pool as visible when
    at least 30 % of its outline pixels are pool-blue in the chosen layer (the
    colour test from the brief). The output is a versioned file
    `data/eval/<area>/swimming_pool_visible.geojson`. A new category
    `swimming_pool_visible` in a new `configs/eval/vienna_<year>.yaml` uses it.
    `swimming_pool` stays `evaluate: false`.
5.  **Pool gate.** With the frozen store, check the G1 accuracy criterion on
    `swimming_pool_visible` in the four areas. If it fails, the lead example
    changes (Q2) before any Space work depends on pools.

The `lb2024` stores stay on disk until the summer store passes the gate; only
the raw store (23 GB) is a disk concern.

### 2. Deploy configuration the app reads

`configs/deploy.yaml` becomes the single source of what the Space serves. It
gains:

```yaml
store: <schema_id of the frozen deploy store>
default_store: <schema_id>__default   # directory name of the subset in the image
default_blocks: [[bx, by], ...]        # the default area, in block indices
region: vienna_full_<year>             # basemap URL, layer, attribution
dataset: {repo: marco-willi/sat-finder-v2-data, revision: <commit sha>}
presets: [pools, ...]                  # files under configs/presets/
```

At startup, `app.py` reads it. Environment variables still override it for
local runs (`SATFINDER_FEATURES`, `SATFINDER_REGION`). The newest-directory
fallback is removed: with no config and no override, the app refuses to start.
The existing `check_region_layer` keeps refusing a basemap layer that differs
from the store's layer. A new check refuses a default store whose schema id
differs from `store`.

### 3. Startup: default store, background download, one swap (decision A)

```text
t=0  container boots
     ├─ open default store from the image, preload (~50 MB, <1 s)
     ├─ train presets on it (background sampled from default_blocks, seed 0)
     ├─ serve  ── phase "default"
     └─ start loader thread:
          snapshot_download(dataset.repo, revision, allow_patterns=store/**)
            (3 tries, backoff 5/20/60 s; on failure: phase "degraded", stay on default)
          open_store(full) → preload (35–44 s locally)
          check schema_id == deploy.store
          retrain presets on full store (same background blocks, same seed)
          ── under the search lock: replace store reference, clear classifier
             cache, heat-tile cache and result cache, bump store version
          phase "full"
```

*   **Default store.** A block subset of the frozen deploy store, written by a
    new script. It copies `schema.json`, `codec.json`, `codec_state.npz`, the
    chosen block files and a filtered `blocks.jsonl`. Its schema id is
    therefore identical to the full store's, so sessions, presets and hit
    patches stay valid across the swap. The size target is about 50 MB
    (roughly 10–12 blocks of 8×8 tiles, about 2.5 × 3.3 km). The area itself
    is Q2.
*   **Holder.** The app reads the served store through one object
    (`StoreHolder`) that holds the current `Variant` and a version number,
    instead of the fixed `variants` dict built once in `create_app`. Every
    request reads the holder once at the start and uses that `Variant` until
    it finishes, so a request never mixes the two stores. The variant switch
    (several stores side by side) stays for local use; the Space serves one.
*   **Presets stay stable across the swap.** Presets are label files (decision
    A). The classifier's background negatives are random store patches, so a
    preset trained on the default store would differ from the same preset
    trained after the swap. Presets therefore sample their background only from
    `default_blocks` with a fixed seed, which gives the same classifier before
    and after the swap. Visitor classes keep sampling from the whole served
    store; they change once at the swap, which the page announces ("all of
    Vienna loaded").
*   **Health.** `/api/health` reports `phase` (`default` | `loading` | `full`
    | `degraded`), the served schema id, the number of blocks, and timings
    (boot → default ready, download, preload, swap). The viewer polls it to
    show "Loading the rest of Vienna… (n %)" and the loaded-area outline. The
    same numbers are the cold-start measurement in G1.

### 4. Concurrent searches (2 cores)

Today every endpoint is a plain `def`, so FastAPI runs them all in its shared
thread pool. A city-wide search, a classifier training run and a burst of
overlay tiles then compete for 2 cores and BLAS threads.

*   **One search worker.** City-wide work (`/api/discover`, `/api/compare`,
    `/api/topk`, classifier training in `/api/heat/query`) is sent to a
    dedicated single-thread executor. At most one search runs at a time and
    gets both BLAS threads.
*   **Bounded queue.** If a search is running and one is already waiting, a
    new request gets `503` with `Retry-After: 1` and a `{"busy": true,
    "position": n}` body. The viewer shows "busy, retrying" and retries.
*   **A newer click cancels the older search.** The viewer sends a
    `client_id` (random, per tab) and a sequence number. When a newer request
    from the same `client_id` arrives, the older one's cancel flag is set. The
    block scan (`scan_store`) checks that flag between blocks and stops. A
    cancelled request answers `409`, which the viewer ignores.
*   **Result cache.** A small LRU (32 entries) maps (store version, labels,
    params, retriever, selection) to the discovery result. Re-running the same
    labels, or switching tabs, costs nothing.
*   **Overlay tiles bypass the queue.** Heat tiles score one block each
    (milliseconds) and stay in the normal thread pool, so panning never waits
    behind a search. The **base map is fetched by the browser straight from
    the Vienna WMTS** and never touches the backend.

### 5. Preset classes and the showcase

*   A preset is a session export (format v2, below) stored in
    `configs/presets/<name>.json`: name, schema id, boxes, hit patches, fixed
    params, plus a `showcase` block: where to fly (a box in global px) and the
    caption.
*   `GET /api/presets` lists them. `POST /api/presets/<name>/discover` runs a
    discovery round with the cached preset classifier (no training on
    request).
*   The "Try it: find pools" button calls that endpoint, flies to the showcase
    box, shows the gallery and then the overlay, and prints the count and time
    from the response ("312 similar spots, 0.8 s").
*   Presets are read-only. "Use as starting point" copies one into the
    visitor's own class.

### 6. Classes and session format v2

Both stages are required before publishing. Stage 1 is **one active class**
plus the read-only presets. Stage 2 is **several named classes** with switching
and cached weights. Stage 1 is built and tested first; stage 2 builds on its
format.

*   **Format v2** (`SCHEMA_VERSION = 2`) adds `geometry` (zoom, patch size,
    block tiles) to `Session`. The `schema_id` it was built on stays, now
    informational. `import_session` reads v1 files and fills `geometry` from
    the zoom plus the defaults of that time (patch 16, block 8).
*   **Compatibility (decision B).**
    *   *Different geometry:* refused, with a message naming both geometries.
    *   *Same geometry, different `schema_id`:* labels, boxes and hit patches
        are kept, stored `iterations` are dropped, `schema_id` is updated to the
        served store, and the response carries `reanchored: true`. The viewer
        then shows "labels from an older feature set; results recomputed".
    *   *Same `schema_id`:* loaded as it is.
*   The rule is implemented once, server side (`annotations/sessions.py`). The
    viewer calls it through a new `POST /api/sessions/check` for
    browser-stored and imported sessions alike, so the local SQLite path and
    the browser path behave the same.
*   The page states that classes are "saved in this browser" and offers export
    and import.

**Stage 2: several classes with cached weights.**

*   **Class list.** The browser keeps several sessions (the viewer already
    keeps an index of sessions in `localStorage`). Each session is one named
    class. Switching class loads its labels and its cached weights. Export
    writes one class per file, as today; a "export all" writes a JSON list of
    v2 sessions.
*   **Cached weights.** A session gains an optional `model` field:

    ```text
    model = {
      w: base64 float32[D],        # D = store dim (256 for pca256_int8)
      b: float,                    # centring already folded in
      fit_id: str,                 # sha256(codec_state.npz [+ center.npy])[:12]
      schema_id: str,
      background_id: str,          # sha1 of the sorted background block list [:12]
      labels_hash: str,            # sha1 of (boxes, labels, hit patches, lr params) [:12]
      seed: int, n_pos, n_neg, n_bg, trained_at
    }
    ```

    The server computes `fit_id` once per store at startup and reports it in
    `/api/info`. Weights are about 1 KB for D = 256.
*   **When the cache is used.** On every discovery or heatmap request with a
    `model`, the server compares `fit_id`, `schema_id`, `background_id` and
    `labels_hash` with what it would train now. All four equal: it uses `w`
    and `b` and skips training. Any difference: it retrains from the labels,
    returns the new `model`, and the viewer stores it. Decision B (labels
    survive rebuilds) therefore holds unchanged: after a rebuild every cache
    misses once and is replaced.
*   **The cache equals a retrain.** Training is deterministic for fixed labels,
    params, background blocks and seed. A test asserts that weights from the
    cache and from a fresh retrain give the same scores (within float32
    tolerance). Without that test a stale cache could silently disagree with
    the labels.
*   **Before and after the swap.** Visitor classes sample their background
    from the whole served store, so `background_id` changes at the swap and
    every cache misses once. Presets sample from `default_blocks`, so theirs
    do not. Presets stay label files (decision A) but the server uses the same
    cache code for them internally.

### 7. Plain-language viewer

Changes to `static/v2/index.html`:

*   **Wording.** "Like this / Not this" instead of positive/negative. "Find
    similar" instead of "Find candidates". "Quick match" and "Trained finder"
    instead of prototype and classifier.
*   **Hidden numbers.** Raw scores ("0.83 · 12p") are hidden; an overlay
    legend explains the colours.
*   **"Advanced" panel.** Thresholds, NMS, selection mode, classifier
    hyper-parameters and the compare view move into a collapsed panel.
*   **Out-of-area click.** A click outside the loaded area shows a hint
    ("this part of Vienna is still loading" or "outside Vienna"), not the red
    422 error. The check runs in the browser against `blocks_px` from
    `/api/info`, which is refreshed after the swap.
*   **Feedback while waiting.** A status line shows the load phase (from
    `/api/health`) and the busy state.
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
    (`/api/heat/query`) only after the gallery arrives. A newer change cancels
    the running search through the per-tab `client_id` (section 4), so fast
    labelling costs one finished search, not one per click. The "Find similar"
    button stays as a manual re-run. The status line names the method in use
    ("Quick match — add 2 Like / 2 Not to train a finder").

### 8. Container and Space

*   `pyproject.toml` gains an `app` dependency group (fastapi, uvicorn,
    numpy, scipy, pillow, pydantic, pyyaml, huggingface-hub) matching what
    `tests/test_online_imports.py` allows. The Dockerfile already asks for it.
*   The Dockerfile copies `configs/deploy.yaml`, `configs/presets/` and the
    default store into the image, so the default area and presets are
    available without any download.
*   **First Space trial runs on the current `lb2024` store.** It can start
    before the summer rebuild. It measures disk, download speed from the HF
    Dataset, wake-up time, preload time and search p95 on real hardware (Q7).
*   The publish check is `scripts/e2e_ui.py` extended to the recruiter path
    (open → showcase → click → label → train) with timings, run against the
    Space URL.

### 9. README and v1

The README is rewritten for a two-minute technical read (G5). Every number in
it comes from a command listed next to it, run on the frozen store, and tagged
with the store id and layer. The v1 decision (G6) is recorded in the README
and in `docs/migration.md`.

### Technical risks

*   **Two copies of the store during the swap.** Preload copies the encoded
    payload into RAM (about 2.8 GB) while the default store (about 50 MB) is
    still live. That fits in 16 GB. The download needs about 2.8 GB of the
    ephemeral disk, which is not yet measured (Q7).
*   **The swap takes the search lock.** A search running at swap time finishes
    on the old store first. A swap therefore waits at most one search round
    (about 1 s).
*   **Cancellation is cooperative.** A cancelled search stops at the next
    block boundary. Classifier training (0.2–0.5 s) cannot be interrupted, so
    the worst-case wait for a new click is one training run plus one block.
*   **Preset stability rests on `default_blocks`.** If the default area is
    changed after the presets are tuned, the presets change too. Both are
    pinned in the same `deploy.yaml`.
*   **Re-anchored labels can be wrong on new imagery (decision B).** The page
    says the results were recomputed. It cannot tell whether a label still
    fits the new imagery.

## Alternatives Considered

### Imagery and data

#### Alternative A: Keep the `lb2024` (spring) imagery

*   **Pros**: No rebuild. Every measured number (codec choice, AP tables,
    debiasing, per-area evaluation) stays valid.
*   **Cons**: Only 71 of 400 labelled pools look like water. The most intuitive
    example fails.
*   **Reason for Rejection**: Rejected by author: the showcase depends on an
    example a visitor recognises at once, and in spring most pools are covered.

#### Alternative B: Use the `lb` layer (currently the 2025 summer flight)

*   **Pros**: Summer imagery, most recent flight.
*   **Cons**: The layer is not tied to a year. 90 of 400 pools visible in the
    colour test, against 166–178 for 2022/2023.
*   **Reason for Rejection**: Rejected by author: when the city publishes 2026
    under `lb`, the streamed base map and the stored features would show
    different images. It is also weaker on pools than both pinned summer years.

#### Alternative C: Use `lb2019` or `lb2020` (summer)

*   **Pros**: Summer flights.
*   **Cons**: A "ViennaGIS" watermark is printed into the image.
*   **Reason for Rejection**: Rejected by author: the watermark is visible
    content that the embeddings would pick up, as with the basemap.at stamp.

#### Alternative D: basemap.at as the Vienna source

*   **Pros**: One source for Vienna and Graz.
*   **Cons**: It is the 2025 flight, with "2025" printed into the tiles.
*   **Reason for Rejection**: Rejected by author: the stamp would need masking,
    and the year-pinned Vienna WMTS has no stamp.

#### Alternative E: Pick the summer year without a pilot build

*   **Pros**: Saves one pilot build (about 2.5k tiles and a short extraction).
*   **Cons**: The year would rest on the colour test only. `lb2022` leads at
    the strict threshold, but `lb2023` was the earlier eye-check choice, and
    neither has been tested with retrieval.
*   **Reason for Rejection**: Rejected by author: a full rebuild costs about
    1.5 GPU hours and 23 GB, and everything after the freeze depends on it. The
    pilot is the cheaper place to be wrong.

### Hosting and startup

#### Alternative F: Paid hardware or persistent storage

*   **Pros**: No re-download on wake-up; a warm Space could avoid the cold
    start entirely.
*   **Cons**: Ongoing cost for a demo with occasional visitors.
*   **Reason for Rejection**: Rejected by author: out of scope for now. A small
    default area in the image covers the first minute instead.

#### Alternative G: A growing store, filled block by block

*   **Pros**: The city fills in gradually; partial results before the full
    download finishes.
*   **Cons**: The block index, the visible extent and three caches change while
    searches run. That needs a versioned index, cache keys that include it, and
    "partial results" messaging.
*   **Reason for Rejection**: Rejected by author: a single swap keeps every
    request on one consistent store. The cost is that nothing outside the
    default area works until the full store is ready.

#### Alternative H: Full index from the start, filled lazily

*   **Pros**: Fewest changes to the app; no swap.
*   **Cons**: "Not downloaded yet" looks the same as "outside Vienna" to the
    scoring code. It depends on the downloader writing files atomically.
*   **Reason for Rejection**: Rejected by author: results would be incomplete
    without anything in the code knowing it, while the UI claims all of
    Vienna.

### Classes and sessions

#### Alternative I: Presets as saved classifier weights

*   **Pros**: The showcase behaves the same before and after the swap, with no
    training at startup.
*   **Cons**: Adds a second class format tied to the codec and centre fit, and
    moves the saved-weights work (G4 stage 2) into the publish path. Every
    refit invalidates the presets.
*   **Reason for Rejection**: Rejected by author: label files reuse the existing
    session format. Sampling the preset background from fixed blocks gives the
    same stability.

#### Alternative J: Labels as the source, weights as a cache

*   **Pros**: Stable showcase with a clean fallback.
*   **Cons**: Two code paths to build and test; the fallback path rarely runs
    and can drift unnoticed.
*   **Reason for Rejection**: Rejected by author for presets: they sample from
    fixed blocks, so a retrain is already stable. The same labels-plus-cache
    pattern was later chosen for visitor classes (stage 2), and presets use
    that code internally; they are still shipped as label files only.

#### Alternative K: Refuse any session from a different store

*   **Pros**: Strictest rule; a class never runs on features it was not built
    on.
*   **Cons**: Every rebuild, including the summer move and any codec refit,
    invalidates every saved class.
*   **Reason for Rejection**: Rejected by author: boxes are map coordinates so
    that labels survive rebuilds. A strict rule throws that away.

#### Alternative L: Refuse across imagery layers, re-anchor within a layer

*   **Pros**: Blocks spring labels from being reused on summer imagery.
*   **Cons**: Needs a layer field and a migration rule for v1 sessions. A
    visitor cannot carry a class to the new flight at all.
*   **Reason for Rejection**: Rejected by author: geometry decides whether a box
    points to the same place; whether the imagery still matches is shown to the
    visitor as "results recomputed", not enforced.

#### Alternative M: Full multi-class workspace first

*   **Pros**: The complete feature from the start.
*   **Cons**: A one-minute visit uses one class at most; grouping, switching
    and saved weights add work before anything is public.
*   **Reason for Rejection**: Rejected by author as an ordering only: one
    active class plus presets is built first, and the class list with cached
    weights follows. Both are required before publishing.

### Scope of the demo

#### Alternative N: Graz-to-Vienna transfer

*   **Pros**: A strong story: a class trained in one city works in another.
*   **Cons**: Needs one shared feature space (frozen Vienna codec and centre for
    Graz, or raw-space weights), a saved-classifier format, a full Graz
    extraction, a region selector, and masking of the "2024" stamp in
    basemap.at tiles.
*   **Reason for Rejection**: Rejected by author (dropped for now, 2026-11-05).
    The concepts brief keeps the findings for a later phase.

#### Alternative O: Fit a separate codec for Graz

*   **Pros**: Each city gets its best compression.
*   **Cons**: Weights trained on one city's codec mean nothing in the other.
*   **Reason for Rejection**: Rejected by author: it rules out transfer, the
    only reason to add Graz.

#### Alternative P: Positional (INSID3-style) debiasing in the demo

*   **Pros**: Removes a measurable positional component (1.24 % of variance).
*   **Cons**: AP change ≤ 0.005 in the benchmark.
*   **Reason for Rejection**: Rejected by author: no measurable gain. It is
    reported in the README as a negative result.

#### Alternative Q: A codec or variant switch in the demo

*   **Pros**: Shows the compression trade-off live.
*   **Cons**: A visitor gains nothing from comparing codecs. A second store
    doubles download and RAM.
*   **Reason for Rejection**: Rejected by author: compression is what makes
    city-wide search possible on 2 cores; the README reports the comparison.

#### Alternative R: Return to Gradio for the UI

*   **Pros**: The framework named in AGENTS.md; built-in Space conventions.
*   **Cons**: The custom OpenSeadragon viewer already does the map, gallery,
    batch review and tiled overlay.
*   **Reason for Rejection**: Rejected by author: Gradio would add a layer
    without adding capability. AGENTS.md is updated instead.

### Concurrency

#### Alternative S: Keep the shared thread pool and only limit BLAS threads

*   **Pros**: No new code.
*   **Cons**: Two searches still run at the same time on 2 cores; one measured
    case took 2.3 s instead of about 1 s.
*   **Reason for Rejection**: Rejected by author: the p95 target of 1.5 s fails
    as soon as two visitors overlap.

#### Alternative S2: A separate small thread pool for overlay tiles

*   **Pros**: Bounds the CPU that a burst of tile requests can take from a
    running search (proposed in the brief, §6).
*   **Cons**: New executor code; tiles in a burst arrive one after another,
    and queued tiles of a superseded query must be dropped.
*   **Reason for Rejection**: Rejected by author: tiles score one block each
    and stay in FastAPI's default pool. The concurrency benchmark in the
    Verification Plan (search p95 with a 50-tile burst) checks that this
    holds; if it fails, this alternative is the fallback.

### v1

#### Alternative T: Merge the v1 and v2 git histories

*   **Pros**: One repository with the full history.
*   **Cons**: More work than archiving; v1's history is small.
*   **Reason for Rejection**: Not rejected. Merging and archiving v1 with a
    pointer are both open until G6. The criteria are in G6.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Performance.** Search p95 below 1.5 s on CPU Basic; overlay tiles never
    queued behind a search; default area usable within 60 s of a wake-up, full
    city within 5 min (G1). Measured on the Space, not only in the local
    2-core emulation.
*   **Memory and disk.** Full store preloaded (about 2.8 GB) plus the default
    store (about 50 MB) in 16 GB RAM. About 2.8 GB of ephemeral disk for the
    download (Q7).
*   **Privacy.** No server-side storage of visitor classes on the Space.
    Classes live in the visitor's browser; the server keeps only short-lived
    in-memory caches (classifier, results, heat tiles).
*   **Licensing and attribution.** Imagery and evaluation labels are Stadt Wien
    open data (CC BY 4.0). The attribution string comes from the region file
    of the served layer and is shown on the map and in the README.
*   **Rollout and rollback.** The served store is pinned by schema id and
    Dataset revision in `configs/deploy.yaml`. Rolling back means pushing the
    previous `deploy.yaml` (and default store) to the Space; the Dataset keeps
    every revision. v1's Space stays up until v2 passes G1 on the real
    hardware.

--------------------------------------------------------------------------------

### Additional Resources

*   [`concepts_brief.md`](concepts_brief.md) — predecessor brief (2026-11-05).
*   [`.pi/plans/PLAN_IMPLEMENTATION.md`](.pi/plans/PLAN_IMPLEMENTATION.md) —
    the step plan this design extends; its Phase 5 is replaced.
*   [`docs/compression_benchmark.md`](docs/compression_benchmark.md) — codec
    choice and B.8 latency numbers.
*   [`docs/insid3.md`](docs/insid3.md) — debiasing negative result.
*   [`docs/migration.md`](docs/migration.md) — v1 feature list (G6 criteria).
*   [`.agents/skills/huggingface-gradio/`](.agents/skills/huggingface-gradio/)
    — vendored HF skill (AGENTS.md convention).

### Future Improvements

*   **Graz and cross-city transfer.** Needs the shared codec, saved-classifier
    format across stores, Graz extraction and stamp masking (brief §2–3). The
    stage 2 `model` cache with `fit_id` is a first step toward it.
*   **Phone layout.** A narrow-screen layout with the showcase and tap-to-label
    (rejected for now in favour of a "desktop only" banner).
*   **Partial results while the city downloads** (growing store, Alternative G),
    if the measured swap time turns out to be long.
*   **Full evaluation grid** (Phase 4.2–4.4) beyond the numbers the README
    needs.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

The work runs in five phases. They replace Phase 5 in
`PLAN_IMPLEMENTATION.md`. Phases 5, 6 and 7a can start at once and in
parallel; 7b needs 5 and 6; 8 comes last. Each phase ends with a testable
outcome. Phases that touch files in `.pi/review/core.md` end with a suggestion
to run `/review-core <phase>` in a fresh session (AGENTS.md); this session does
not run it.

```text
Phase 5  Imagery refresh ─────────────┐
Phase 6  Classes + plain UI ──────────┼──► Phase 7b  Public Space (G1 gate) ──► Phase 8  README + v1
Phase 7a Container + Space trial ─────┘
```

Open questions still settled during implementation, by measurement:

*   **Q1** (year) at the end of step 5.1.
*   **Q2** (default area, lead example) at step 5.5 and step 7b.1.
*   **Q6** (one-click accuracy) at the pool gate, step 5.5.
*   **Q7** (Space limits) in step 7a.3.

Each answer is written into `docs/imagery_refresh.md` or `docs/space.md` and
into `configs/deploy.yaml` where it is a setting.

### Phase 5 — Imagery refresh (summer flight)

**Step 5.1 — Pilot build of both years.**

#### 1. `configs/regions/vienna_pilot_inner_lb2022.yaml` (Create)

*   **Type / Scope**: Region config.
*   **Proposed Changes**: Copy of `vienna_pilot_inner.yaml` with `name`,
    `url_template` (`.../wmts/lb2022/farbe/google3857/{z}/{y}/{x}.jpeg`) and
    `layer: lb2022`. Same bbox, zoom and attribution. Why: a new layer is a new
    source; editing the old file would change the meaning of existing stores.

#### 2. `configs/regions/vienna_pilot_inner_lb2023.yaml` (Create)

*   **Type / Scope**: Region config.
*   **Proposed Changes**: As above for `lb2023`.

#### 3. `scripts/mark_visible_pools.py` (Create)

*   **Type / Scope**: Offline script (may use pyvips / numpy; not online).
*   **Proposed Changes**: For one eval area and one layer: read the FMZK
    `Schwimmbecken` polygons that the eval builder already loads, rasterise
    each outline at z18, read the matching tiles from `tile_root(layer)`, and
    compute the share of outline pixels in the pool-blue range (hue 155–220°,
    saturation and value above the brief's limits). Write
    `<data>/eval/<area>/swimming_pool_visible.geojson` with every pool, its
    blue share and `visible = share >= 0.30`, plus `meta.json` fields `layer`,
    `threshold`, `script_version`. Why: pools are the lead example, and only
    about 45 % of labelled pools look like water even in summer (brief §4).

#### 4. `src/satfinder/eval/datasets.py` (Modify)

*   **Type / Scope**: Python module (core: evaluation set).
*   **Proposed Changes**: `EvalConfig` categories may name a `filter_file`
    (relative to the area directory) and a `filter_property` (`visible`). The
    builder then keeps only features whose property is true as positives, and
    marks the others as ignored (`-1`), not negative. Why: a covered pool is
    still a pool; counting it as a negative would punish correct hits.
    `EvalSet.validate` checks that the filter file's `layer` equals the
    config's `layer`.

#### 5. `configs/eval/vienna_lb2022.yaml` and `configs/eval/vienna_lb2023.yaml` (Create)

*   **Type / Scope**: Eval config.
*   **Proposed Changes**: Same areas, thresholds and split as
    `configs/eval/vienna.yaml`; a new top-level `layer:`; a new category
    `swimming_pool_visible` (FMZK `Schwimmbecken`, `kind: object`,
    `filter_file: swimming_pool_visible.geojson`, `evaluate: true`).
    `swimming_pool` stays `evaluate: false`. Why: the eval labels depend on the
    layer through the visibility filter; `vienna.yaml` stays as the `lb2024`
    record.

#### 6. `scripts/build_eval_dataset.py` (Modify)

*   **Type / Scope**: Offline script (core: evaluation set).
*   **Proposed Changes**: Pass the filter through to `EvalConfig`. Write the
    layer into each area's `meta.json`. Output goes to
    `<data>/eval/<layer>/<area>/` when the config has a `layer`, so `lb2024`
    eval sets are not overwritten. `default_eval_path` gains a `layer`
    argument.

#### 7. `notebooks/pilot_year_choice.ipynb` (Create)

*   **Type / Scope**: Notebook (notebook template from the `notebooks` skill).
*   **Proposed Changes**: For the pilot area in both layers: visible-pool
    counts at 30 % and 50 %; a contact sheet of 16 visible pools per layer at
    256 px each (the brief's sheet was too small); one-click AP and P@10 and
    classifier AP at n = 20 on `swimming_pool_visible`, `water_body` and
    `sport_field` (via `bench_retrieval.py` / `bench_classification.py` with
    `--eval pilot --eval-config vienna_<layer>`). Why: the year decision needs
    retrieval numbers, not only colour counts.

#### 8. `docs/imagery_refresh.md` (Create)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**: Records the pilot results, the chosen year (Q1) with
    the reason, the freeze record (step 5.3: raw store id, deploy store id,
    `fit_id`, fit blocks hash, date) and the pool-gate result (step 5.5).
    Why: every later number refers to this store; the reason for the year must
    survive the session.

**Testable outcome 5.1:** both pilot stores built; the notebook shows the
comparison; the author records the year in `docs/imagery_refresh.md`.

**Step 5.2 — Full build of the chosen year.**

#### 9. `configs/regions/vienna_full_lb20YY.yaml` (Create, YY = chosen year)

*   **Type / Scope**: Region config.
*   **Proposed Changes**: Copy of `vienna_full.yaml` for the chosen layer.
    `vienna_full.yaml` (`lb2024`) stays.

#### 10. `src/satfinder/eval/bench.py` (Modify)

*   **Type / Scope**: Python module (core: codec fit leakage).
*   **Proposed Changes**: `blocks_outside_test(raw, es)` accepts a sequence of
    `EvalSet`s and returns blocks that overlap none of their test areas
    (union). The single-set call keeps working. Why: centre and codec must be
    fitted outside all four test areas (brief §4; leakage caveat from 4.1).

#### 11. `scripts/fit_center.py` (Modify)

*   **Type / Scope**: Offline script.
*   **Proposed Changes**: `--exclude-eval` takes a list of areas; the value
    `all` means every area of `--eval-config`. The default becomes `all` with
    `--eval-config vienna`. The fit provenance in `center.json` records the
    excluded areas.

#### 12. `scripts/compress_store.py` (Modify)

*   **Type / Scope**: Offline script.
*   **Proposed Changes**: Same `--exclude-eval` list / `all` handling and
    `--eval-config`, passed to `blocks_outside_test`. The excluded areas join
    the `fit` provenance, so the existing refuse-to-reuse check covers them.

#### 13. `Makefile` (Modify)

*   **Type / Scope**: Build configuration (follow the `makefile` skill).
*   **Proposed Changes**:
    *   `build-vienna` takes `REGION ?= vienna_full` and `EVAL_CONFIG ?=
        vienna`, and runs extract → `fit_center.py --exclude-eval all` →
        `compress_store.py $(DEPLOY_CODEC) --exclude-eval all`. The deploy
        codec is read from the new `codec:` key, as today.
    *   New `pilot-years` runs download + extract + centre for both pilot
        regions.
    *   New `pool-visibility LAYER=... AREAS=...` calls
        `mark_visible_pools.py`.
    *   `eval-data` takes `EVAL_CONFIG`.

**Step 5.3 — Freeze.** After 5.2, write the deploy store id into
`configs/deploy.yaml` (`store:`) and the freeze record into
`docs/imagery_refresh.md`. No file changes beyond those two.

**Step 5.4 — Evaluation rebuild.** `make pool-visibility` for the four areas,
then `make eval-data EVAL_CONFIG=vienna_lb20YY`. No new files.

**Step 5.5 — Pool gate.** Run `bench_retrieval.py` on the frozen store for
`swimming_pool_visible` in all four areas: one-click P@10 (G1: ≥ 7 of 10 in ≥ 3
of 4 areas) and preset-style classifier P@10. Record the result in
`docs/imagery_refresh.md`. If one-click fails but the classifier passes, the G1
criterion is narrowed to the showcase (Q6); if both fail, the lead example
changes (Q2) and the gate is re-run for the new category.

**Testable outcome Phase 5:** frozen store id in `deploy.yaml`; centre and
codec fit provenance list all four areas as excluded; eval sets for the new
layer validate; pool gate recorded. → `/review-core 5` (bench exclusion,
eval filter).

### Phase 6 — Classes and plain-language viewer

**Step 6.1 — Session format v2 and compatibility rule.**

#### 14. `src/satfinder/annotations/models.py` (Modify)

*   **Type / Scope**: Pydantic models.
*   **Proposed Changes**: `SCHEMA_VERSION = 2`. New `Geometry` model (`zoom`,
    `patch_size`, `block_tiles`). New `ClassModel` model with the fields in
    Technical Plan §6 (`w` as base64 string, `b`, `fit_id`, `schema_id`,
    `background_id`, `labels_hash`, `seed`, counts, `trained_at`). `Session`
    gains `geometry: Geometry` and `model: ClassModel | None = None`. `zoom`
    stays for v1 readers.

#### 15. `src/satfinder/annotations/sessions.py` (Modify)

*   **Type / Scope**: Python module (core: compatibility rule).
*   **Proposed Changes**:
    *   `import_session` accepts versions 1 and 2. A v1 file gets
        `geometry = (zoom, 16, 8)` and `model = None`.
    *   New `check_compatibility(session, schema) -> (session, status)`, where
        status is `ok`, `reanchored` or `refused`:
        *   geometry differs → `refused` (raises `SessionMismatchError` with
            both geometries);
        *   `schema_id` differs → `reanchored`: `iterations` cleared, `model`
            cleared, `schema_id` set to the served store;
        *   otherwise → `ok`.
    *   New `labels_hash(session)`.

#### 16. `src/satfinder/annotations/db.py` (Modify)

*   **Type / Scope**: SQLite store (core: persistence).
*   **Proposed Changes**: Migration to `user_version` 4: add columns
    `geometry_json` and `model_json` to `sessions`. Rows from older versions
    get the v1 defaults on read. Why: local sessions must round-trip the same
    fields as browser sessions.

**Step 6.2 — Classifier: fixed background blocks, cached weights,
cancellation.**

#### 17. `src/satfinder/retrieval/linear.py` (Modify)

*   **Type / Scope**: Python module (core: learning).
*   **Proposed Changes**:
    *   `build_training_set(..., background_blocks=None)` passes the block list
        to `store.sample_patches(..., blocks=...)`.
    *   `LogisticRetriever.to_model(...) -> ClassModel` and
        `LogisticRetriever.from_model(model) -> LogisticRetriever` (sets `w`
        and `b`; `info` marks `cached: true`).

#### 18. `src/satfinder/retrieval/scan.py` (Modify)

*   **Type / Scope**: Python module (core: scan).
*   **Proposed Changes**: `scan_store(..., should_stop: Callable[[], bool] |
    None = None)`. It checks the flag before each block and raises
    `SearchCancelled` when it is set. No other behaviour changes.

#### 19. `src/satfinder/features/store.py` (Modify)

*   **Type / Scope**: Python module.
*   **Proposed Changes**: New cached property `fit_id`: sha256 over
    `codec_state.npz` and `center.npy` when present (raw stores: `center.npy`
    only; neither: the string `"none"`), first 12 hex. New
    `block_set_id(blocks)` helper: sha1 of the sorted list, first 12 hex. Why:
    the schema id does not change with the fit, so a cache key needs its own
    fit fingerprint.

#### 20. `src/satfinder/app/session_service.py` (Modify)

*   **Type / Scope**: Python module (core: candidate loop).
*   **Proposed Changes**:
    *   `train_logistic(store, anns, params, *, background_blocks=None, model=None)`
        returns `(retriever, model, cached: bool)`. It uses `model` when
        `fit_id`, `schema_id`, `background_id` and `labels_hash` all match,
        and otherwise trains and builds a new `ClassModel`.
    *   `discover` and `compare` take `model`, `background_blocks` and
        `should_stop`, and return the model used.

**Step 6.3 — Search gate, store holder, presets (online runtime).**

#### 21. `src/satfinder/app/search_gate.py` (Create)

*   **Type / Scope**: Python module (online).
*   **Proposed Changes**:
    *   `SearchGate` holds a single-thread `ThreadPoolExecutor`, a counter of
        waiting jobs (`max_waiting = 1`), and `latest[client_id] -> seq`.
    *   `async run(client_id, seq, fn)`: if a job is running and one is already
        waiting, raise `Busy(position)`. Otherwise set `latest[client_id] =
        seq`, mark any older token of that client cancelled, and run
        `fn(should_stop)` in the executor.
    *   `should_stop()` returns true when a newer seq exists for the client or
        the token was cancelled.
    *   `exclusive()` is a context manager the swap uses: it waits for the
        running job and blocks new ones while held.

#### 22. `src/satfinder/app/runtime.py` (Create)

*   **Type / Scope**: Python module (online).
*   **Proposed Changes**:
    *   `StoreHolder`: `current() -> (Variant, version)` and
        `swap(new_store)`, which runs under `gate.exclusive()`, replaces the
        `Variant`, bumps the version, and clears the classifier cache, the
        `HeatTiles` cache and the result cache.
    *   `Phase` enum: `default`, `loading`, `full`, `degraded`.
    *   `Loader(thread)` runs `huggingface_hub.snapshot_download(repo_id,
        repo_type="dataset", revision, allow_patterns=f"{store}/**",
        local_dir=SATFINDER_DATA_DIR)`, retried 3 times with 5, 20 and 60 s
        backoff. It then runs `open_store`, checks the schema id against
        `deploy.store`, preloads, retrains presets on the new store, and calls
        `swap`.
    *   Timings go into a `Timings` dataclass: boot, default ready, download
        start and end, preload, swap.
    *   Any exception sets `degraded`, keeps the default store, and logs it.

#### 23. `src/satfinder/app/presets.py` (Create)

*   **Type / Scope**: Python module (online).
*   **Proposed Changes**:
    *   `PresetRegistry.load(dir, names)` reads `configs/presets/<name>.json`
        (v2 sessions with an extra `showcase: {box, caption}`).
    *   `train(store, default_blocks)` trains each preset with
        `background_blocks = default_blocks` and seed 0, keeping the model in
        memory.
    *   `discover(name, store, should_stop)` runs a round with the cached
        model.
    *   It refuses a preset whose geometry differs from the store and
        re-anchors one whose `schema_id` differs (same rule as sessions).

#### 24. `src/satfinder/app/api.py` (Modify)

*   **Type / Scope**: FastAPI app.
*   **Proposed Changes**:
    *   **Signature:** `create_app` takes a `StoreHolder`, a `SearchGate`, a
        `PresetRegistry` and `Timings` (built by `app.py`; tests pass small
        ones). The multi-variant path stays for `scripts/serve.py`: the holder
        then contains several variants and never swaps.
    *   **Request fields:** `DiscoverRequest`, `HeatQueryRequest` and
        `TopKRequest` gain `client_id: str | None`, `seq: int = 0` and `model:
        ClassModel | None`.
    *   **Gated endpoints:** `/api/discover`, `/api/compare`, `/api/topk` and
        the classifier part of `/api/heat/query` run through `gate.run`.
        `Busy` returns 503 with `Retry-After: 1` and `{"busy": true,
        "position": n}`. `SearchCancelled` returns 409.
    *   **Responses:** they carry the model used (`model`, `cached`) so the
        viewer can store it.
    *   **Result cache:** an LRU of 32 entries keyed by (holder version, labels
        hash, params, retriever, selection, index), checked before
        `gate.run`.
    *   **`/api/health`:** `phase`, `schema_id`, `n_blocks`, `timings`,
        `download_progress` (bytes done / total, from the loader).
    *   **`/api/info`:** adds `fit_id`, `phase`, `geometry` and `presets`
        (name, caption, showcase box). It is re-fetched by the viewer after
        the swap.
    *   **`GET /api/presets` and `POST /api/presets/{name}/discover`** (gated).
    *   **`POST /api/sessions/check`:** body is a session; returns `{status,
        session}` or 409 with the refusal message.
    *   **Heat tiles** stay outside the gate; their cache key includes the
        holder version.

#### 25. `src/satfinder/app/heat_tiles.py` (Modify)

*   **Type / Scope**: Python module.
*   **Proposed Changes**: `clear()` for the swap; query id includes the store
    version so tiles from the default store are never served after the swap.

#### 26. `configs/presets/pools.json` (Create)

*   **Type / Scope**: Preset class (v2 session + `showcase`).
*   **Proposed Changes**: Labels made by the author on the frozen store
    (step 7b.1), exported from the viewer, then checked by
    `scripts/make_preset.py`. Placeholder until then: the file is created in
    7b.1, not before. If the pool gate changes the lead example, the file is
    named after the new class.

#### 27. `scripts/make_preset.py` (Create)

*   **Type / Scope**: Offline script.
*   **Proposed Changes**: Input: an exported session, a name, a caption and a
    showcase box. It validates the session against the frozen store (geometry,
    schema id), all boxes inside `default_blocks`, at least 2 positive and 2
    negative labels, and the showcase box inside `default_blocks`. It runs the
    preset with `background_blocks = default_blocks` and prints P@12 against
    `swimming_pool_visible` where the eval area overlaps. It writes
    `configs/presets/<name>.json`.

**Step 6.4 — Viewer.**

#### 28. `static/v2/index.html` (Modify)

*   **Type / Scope**: Viewer (HTML + JS, single file).
*   **Proposed Changes**:
    *   **Wording:** "Like this / Not this", "Find similar", "Quick match",
        "Trained finder". The help line no longer mentions Alt or Shift as the
        only way.
    *   **Like/Not toggle** next to the map; Shift still flips it for one click.
        Alt-drag stays for boxes.
    *   **Auto-search:** every label change starts `/api/discover` after 300 ms,
        then `/api/heat/query` after the gallery arrives. A per-tab `client_id`
        (random, kept in `sessionStorage`) and an increasing `seq` go with each
        request. 409 is ignored; 503 shows "busy, retrying" and retries after
        `Retry-After`.
    *   **Status line:** shows the method in use and what is needed for the
        trained finder ("add 2 Like / 2 Not").
    *   **Raw scores hidden** in cards and status; an overlay legend (low → high
        similarity, or probability for the trained finder).
    *   **"Advanced" `<details>` panel** for every `SessionParams` control,
        selection mode and the compare view.
    *   **Out-of-area click:** checked against `blocks_px` in the browser. It
        shows "This part of Vienna is still loading" during `default` /
        `loading`, and "Outside the searchable area" otherwise. No request is
        sent.
    *   **Load status:** polls `/api/health` every 2 s until `full` or
        `degraded`. It shows the progress, then "All of Vienna loaded" once,
        re-fetches `/api/info`, and redraws the loaded-area outline.
    *   **Showcase button** "Try it: find pools" (caption from the preset). It
        flies to the showcase box, calls `/api/presets/{name}/discover`, shows
        the gallery, then the overlay, and prints "N similar spots, T s".
        "Use as starting point" copies the preset into a new class.
    *   **Stage 2 class list:** a dropdown of the visitor's classes from the
        `localStorage` index, with new, rename, delete and switch. Each class
        stores its `model` from the last response. "Export all" and "Import"
        (one file or a list).
    *   **Session check:** every load from `localStorage` and every import goes
        through `/api/sessions/check`. `reanchored` shows "Labels from an older
        feature set; results recomputed"; `refused` shows the server message.
    *   **"Saved in this browser"** note next to the class list.
    *   **Desktop banner** as in Technical Plan §7.

**Testable outcome Phase 6:** unit and API tests below pass; `scripts/e2e_ui.py`
passes locally against the `lb2024` store with the new flow. → `/review-core 6`
(compatibility rule, background blocks, cache equality, scan cancellation,
migration v4).

### Phase 7 — Space

**Phase 7a — Container and infrastructure trial (on `lb2024`, can start now).**

#### 29. `pyproject.toml` and `uv.lock` (Modify)

*   **Type / Scope**: Build configuration.
*   **Proposed Changes**: New dependency group `app = ["fastapi", "uvicorn",
    "numpy", "scipy", "pillow", "pydantic", "pyyaml", "huggingface-hub"]`
    (versions as already locked). `huggingface-hub` stays in `offline` too.
    Regenerate `uv.lock` with `uv lock`. Why: the Dockerfile asks for `--group
    app`, which does not exist, so the build fails today.

#### 30. `src/satfinder/deploy.py` (Create)

*   **Type / Scope**: Python module (online).
*   **Proposed Changes**: Pydantic `DeployConfig` (`codec`, `store`,
    `default_store`, `default_blocks`, `region`, `dataset: {repo, revision}`,
    `presets`, plus the existing `fallback_*` / `raw_reference` keys as
    optional) and `load_deploy(path=REPO_ROOT/"configs/deploy.yaml")`.

#### 31. `configs/deploy.yaml` (Modify)

*   **Type / Scope**: Config.
*   **Proposed Changes**: New keys as in Technical Plan §2. For 7a they point
    to the current `lb2024` `pca256_int8` store and region `vienna_full`;
    after the freeze (5.3) to the summer store.

#### 32. `app.py` (Modify)

*   **Type / Scope**: Entry point.
*   **Proposed Changes**:
    *   Load `DeployConfig`. `SATFINDER_FEATURES` and `SATFINDER_REGION`
        still override it locally.
    *   Open the default store from `SATFINDER_DEFAULT_DIR` (image path
        `/app/default/<default_store>`) and check that its schema id equals
        `store`.
    *   Run `check_region_layer`, then preload the default store and train
        the presets.
    *   Build the `StoreHolder`, `SearchGate`, `Timings` and `create_app`,
        and start the `Loader` unless `SATFINDER_NO_DOWNLOAD=1` (tests and
        local).
    *   Remove the newest-directory fallback.

#### 33. `scripts/serve.py` (Modify)

*   **Type / Scope**: Local entry point.
*   **Proposed Changes**: Default `--features` and `--region` from
    `deploy.yaml` instead of the newest directory. Wraps the stores in a
    non-swapping `StoreHolder` and a `SearchGate`, so local runs use the same
    request path as the Space.

#### 34. `scripts/make_default_store.py` (Create)

*   **Type / Scope**: Offline script.
*   **Proposed Changes**: Input: a source store directory and either a block
    list or a lat/lon bbox. It copies `schema.json`, `codec.json`,
    `codec_state.npz`, `center.json` / `center.npy` if present, the block
    files of the listed blocks, and the matching `blocks.jsonl` lines into
    `<out>/<schema_id>/`. It checks that the copy opens with `open_store`,
    that its schema id equals the source's, and that its `fit_id` equals the
    source's. It prints the size and the block list for `deploy.yaml`.

#### 35. `scripts/publish_store.py` (Create)

*   **Type / Scope**: Offline script.
*   **Proposed Changes**: Creates the Dataset repo `dataset.repo` if missing
    (public, CC BY 4.0 dataset card with attribution) and uploads one store
    directory with `huggingface_hub.upload_large_folder` under the path
    `<schema_id>/`. It prints the resulting commit sha, which the author
    copies into `deploy.yaml` (`dataset.revision`). It refuses to upload a
    raw fp16 store (size and `codec` check).

#### 36. `Dockerfile` (Modify)

*   **Type / Scope**: Container.
*   **Proposed Changes**: `COPY configs/deploy.yaml configs/presets/
    configs/regions/` and `COPY data/default/ /app/default/`. Set
    `SATFINDER_DEFAULT_DIR=/app/default` and `SATFINDER_DATA_DIR=/data`
    (writable, ephemeral). Create `/data` owned by the runtime user (HF
    Spaces run as uid 1000). The `uv sync --group app` line stays and now
    resolves. The `CMD` stays.

#### 37. `.dockerignore` (Modify)

*   **Type / Scope**: Container.
*   **Proposed Changes**: Keep `data` excluded but add `!data/default/`, so
    only the default store enters the build context.

#### 38. `space/README.md` (Create)

*   **Type / Scope**: Space card.
*   **Proposed Changes**: HF front matter (`title`, `sdk: docker`,
    `app_port: 7860`, `license: mit`), a short description, attribution, and
    a link to the GitHub repo. Why: the GitHub README should not start with
    YAML front matter; the push target copies this file as the Space's
    `README.md`.

#### 39. `Makefile` (Modify, second part)

*   **Type / Scope**: Build configuration.
*   **Proposed Changes**:
    *   `default-store` (calls `make_default_store.py` with `deploy.yaml`
        values).
    *   `publish-store` (calls `publish_store.py`).
    *   `docker` (build and run with `--cpus=2 --memory=16g`).
    *   `space-push` (uploads the app files and `space/README.md` as
        `README.md` to the Space with `hf upload --repo-type space`).
    *   `e2e` and `e2e-space URL=...`.

#### 40. `.agents/skills/<hf-hub-skill>/` (Create, if one exists upstream)

*   **Type / Scope**: Vendored skill (AGENTS.md convention).
*   **Proposed Changes**: Check `huggingface/skills` for a skill covering the
    `hf` CLI, Dataset upload or Docker Spaces, and vendor it next to
    `huggingface-gradio`. If none fits, record that in `docs/space.md`.

#### 41. `docs/space.md` (Create)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**:
    *   **Measured Space limits (Q7):** disk, download speed, wake-up,
        preload, swap, and search p95 under the concurrency scenario.
    *   **The data path:** Dataset repo, revision, default store.
    *   **The deploy and rollback procedure:** push the previous `deploy.yaml`
        and default store.

**Step 7a.3 — Trial.** Build the image from a clean checkout, run it locally
with 2 CPUs and 16 GB, then push it to a private Space on the `lb2024` store.
Measure everything in `docs/space.md`.

**Phase 7b — Public Space (after Phases 5 and 6).**

*   **7b.1:** Choose the default area (Q2) on the frozen store: candidates
    are inner-city blocks with visible pools in the gallery at the showcase
    box. Then run `make default-store`, label the preset in the viewer, and
    run `scripts/make_preset.py`.
*   **7b.2:** `make publish-store`, then pin the revision in `deploy.yaml`.
*   **7b.3:** `make space-push`, then `make e2e-space` and the concurrency
    benchmark against the Space URL. Make the Space public only when every G1
    criterion passes; record the numbers in `docs/space.md`.

#### 42. `scripts/e2e_ui.py` (Modify)

*   **Type / Scope**: Browser test (Playwright, not pytest).
*   **Proposed Changes**:
    *   `--url` (default localhost) and `--cold` (expects phase `default`
        first). The existing scenario is kept.
    *   **New recruiter scenario:** open → showcase → assert ≥ 8 of the first
        12 cards fall in visible pools (via `swimming_pool_visible` when the
        area overlaps, else a pinned list of expected boxes in the preset
        file) → click a pool → label 2 Like / 2 Not → assert the trained
        finder is used.
    *   Each step is timed. The run exits non-zero when the total is above
        60 s or any assertion fails.
    *   Writes a JSON report to `logs/e2e/<timestamp>.json`.

#### 43. `scripts/bench_discover.py` (Modify)

*   **Type / Scope**: Benchmark script.
*   **Proposed Changes**: `--url` to run against a live server, and
    `--concurrency 2 --tile-burst 50` to run two clients and a burst of
    overlay-tile requests at the same time. It reports p50 and p95 of search
    rounds, the 503 rate, and p95 of tile latency.

### Phase 8 — README, plan and v1

#### 44. `README.md` (Modify)

*   **Type / Scope**: Documentation (rewrite).
*   **Proposed Changes**:
    *   Pitch, Space link, and a short GIF of the showcase.
    *   Offline/online diagram.
    *   **Results table**, each row with its command, store id and layer:
        centring gain, compression trade-off, quick match against
        classifier (noting the unequal label counts), and the per-area
        spread.
    *   "What did not work" (positional debiasing).
    *   Known limits: desktop only, labels re-anchored across rebuilds,
        pools visible in about 45 % of labels.
    *   Attribution, and how to run locally.
    *   A note that the default area was chosen partly for how well it
        shows off.

#### 45. `AGENTS.md` (Modify)

*   **Type / Scope**: Agent instructions.
*   **Proposed Changes**: Replace "Gradio UI (mounted on FastAPI)" with
    "FastAPI backend + custom OpenSeadragon viewer (`static/v2/`)". Name the
    summer layer, `configs/deploy.yaml` as the source of what is served, and
    the vendored HF skills.

#### 46. `.pi/plans/PLAN_IMPLEMENTATION.md` (Modify)

*   **Type / Scope**: Plan.
*   **Proposed Changes**:
    *   Fix the status line so it agrees with the progress list.
    *   Replace Phase 5 with Phases 5–8 from this design (steps and testable
        outcomes, linking to the design file).
    *   Mark decision 11 (`lb2024`) superseded by the summer-layer decision,
        and decision 16 (Graz) dropped for now.
    *   Sort the decision table numerically (13 before 14).
    *   Move the dated history (the "2026-11-04 findings", "B.8 follow-ups"
        and "(was)" notes, about 165 lines) to the new history file.
    *   Mark Phase 4.2–4.4 as reduced to what the README needs.

#### 47. `.pi/plans/PLAN_HISTORY.md` (Create)

*   **Type / Scope**: Plan history.
*   **Proposed Changes**: Receives the moved history verbatim, with dates.

#### 48. `.pi/review/core.md` (Modify)

*   **Type / Scope**: Review manifest.
*   **Proposed Changes**: New rows:
    *   **Online runtime:** `app/runtime.py` swap under the gate,
        `app/search_gate.py` busy/cancel, `app/presets.py`.
    *   **Class cache:** `linear.py` `to_model` / `from_model`,
        `session_service.train_logistic` cache match.
    *   **Compatibility rule:** `annotations/sessions.py`
        `check_compatibility`.
    *   **Eval visibility filter:** `eval/datasets.py`,
        `scripts/mark_visible_pools.py`.
    *   **Multi-area exclusion:** `eval/bench.py`.

#### 49. `docs/migration.md` (Modify)

*   **Type / Scope**: Documentation.
*   **Proposed Changes**: Add a "v1 decision" section with each v1 feature
    and its v2 status, v2 against v1 on v1's own regions (one-click and
    classifier on `vienna_central_v1` with the summer store), and the
    decision: merge, or archive with a pointer. The v1 repository actions
    (tag `v1-final`, README pointer, keep the v1 Space up until v2 passes
    G1) are done in that repository and listed here as a checklist.

### Tests

#### 50. `tests/annotations/test_store.py` (Modify)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   v1 export imports as v2 with default geometry.
    *   v2 round-trips (browser JSON and SQLite), including `model`.
    *   `check_compatibility`: geometry change → refused; schema id change →
        reanchored with iterations and model cleared; same → ok.
    *   SQLite migration from v3 to v4 keeps existing rows.

#### 51. `tests/retrieval/test_linear.py` (Modify)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   `background_blocks` limits the sample to those blocks.
    *   Same labels, params, blocks and seed → identical weights.
    *   `from_model(to_model(r))` scores equal `r` within 1e-6.
    *   Training on a default-area subset store and on the full store with
        the same `background_blocks` gives identical weights.

#### 52. `tests/retrieval/test_scan.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**: `should_stop` true from the start → raises before
    the first block. Set after k blocks → raises after exactly k blocks.
    `None` → unchanged results (equality with the current behaviour on the
    synthetic world).

#### 53. `tests/app/test_session_service.py` (Modify)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   Cache hit when all four ids match (no training: `cached` true and
        `train_ms` absent).
    *   Miss on each single id change.
    *   Cached and retrained discovery give the same candidates.

#### 54. `tests/app/test_search_gate.py` (Create)

*   **Type / Scope**: Unit tests (asyncio).
*   **Proposed Changes**:
    *   One job at a time (no overlap of a recorded start/end).
    *   A third concurrent request → `Busy`.
    *   A newer seq from the same client cancels the older job
        (`should_stop` true; the older job raises `SearchCancelled`).
    *   Different clients do not cancel each other.
    *   `exclusive()` waits for the running job and blocks new ones.

#### 55. `tests/app/test_runtime.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   With a fake downloader writing a full synthetic store: phase goes
        `default` → `loading` → `full`; after the swap `/api/info` lists the
        full blocks and `fit_id` is unchanged.
    *   A request started before the swap finishes on the old store
        (recorded store id).
    *   Caches are empty after the swap.
    *   Downloader failure 3 times → `degraded`, still serving the default
        store.
    *   Schema id mismatch of the downloaded store → `degraded`, no swap.

#### 56. `tests/app/test_api.py` and `tests/app/test_api_discover.py` (Modify)

*   **Type / Scope**: API tests.
*   **Proposed Changes**:
    *   `/api/health` fields.
    *   `/api/info` has `fit_id`, `phase`, `geometry` and `presets`.
    *   503 with `Retry-After` when busy; 409 on cancellation.
    *   The response carries `model`, and a second call with that model
        reports `cached`.
    *   `/api/sessions/check` returns all three outcomes.
    *   `/api/presets/{name}/discover` returns candidates.
    *   The result cache returns the same body for a repeated request.

#### 57. `tests/app/test_presets.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   A preset trained on the default subset and on the full store gives
        the same weights.
    *   A preset with a different geometry is refused at load; one with a
        different `schema_id` is re-anchored.

#### 58. `tests/features/test_default_store.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**: On a synthetic codec store, check that
    `make_default_store`:
    *   gives the same schema id and `fit_id`;
    *   gives identical `block_dots` on the copied blocks;
    *   gives no other blocks;
    *   refuses an empty block list.

#### 59. `tests/eval/test_datasets.py` (Modify)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   Filtered category: invisible features become `-1`, visible ones
        positive.
    *   Layer mismatch between filter file and config → validation error.
    *   `blocks_outside_test` with two eval sets excludes the union.

#### 60. `tests/test_deploy.py` (Create)

*   **Type / Scope**: Config tests.
*   **Proposed Changes**: `configs/deploy.yaml` validates as `DeployConfig`.
    The region's layer exists, and each preset file exists and has the same
    geometry. When the store directory is present locally: its layer equals
    the region's layer, and `default_blocks` is a subset of its blocks
    (skipped without data).

#### 61. `tests/test_online_imports.py` (Modify)

*   **Type / Scope**: Import guard.
*   **Proposed Changes**: Add `satfinder.app.runtime`,
    `satfinder.app.search_gate`, `satfinder.app.presets` and
    `satfinder.deploy` to the online modules checked. `huggingface_hub` is
    allowed.

#### 62. `tests/test_smoke.py` (Modify)

*   **Type / Scope**: Smoke tests.
*   **Proposed Changes**: Each region file's `layer` matches the layer in its
    `url_template`. The new pilot and full region files load.

### Verification Plan

*   **Build:** `docker build -t satfinder-app .` from a clean checkout, then
    `make docker`. The app starts in phase `default` without network access
    (`SATFINDER_NO_DOWNLOAD=1`) and serves the showcase.
*   **Unit and API tests:** `make tests` (no GPU), plus `make tests-gpu` once
    per phase (v1 regression).
*   **Static analysis and linting:** `pre-commit run -a` (ruff, mypy as
    configured).
*   **Coverage:** no new global threshold. Every new module in
    `src/satfinder/app/` and the compatibility rule have tests for each branch
    listed above.
*   **Local end to end:** `make serve`, then `uvx --from playwright python
    scripts/e2e_ui.py` (recruiter scenario, exit code 0).
*   **Space (G1 gate):**
    *   `make e2e-space URL=<space> --cold` after the Space has slept: total
        under 60 s, default ready under 60 s, full under 5 min (from
        `/api/health` timings).
    *   `scripts/bench_discover.py --url <space> --concurrency 2 --tile-burst
        50`: search p95 under 1.5 s, tile p95 not above the idle tile p95 by
        more than 100 ms.
    *   Pool gate numbers from step 5.5 in `docs/imagery_refresh.md`.
*   **Core review:** `/review-core 5` and `/review-core 6` in fresh sessions
    before Phase 7b.

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
