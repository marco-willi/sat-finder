# The demo Space: limits, data path, deploy and rollback

Design: [`docs/designs/publish_demo.md`](designs/publish_demo.md) §3, §8 and §10; plan step 7a.3.

## Host

- **Space:** [`marco-willi/sat-finder`](https://huggingface.co/spaces/marco-willi/sat-finder)
  (Docker SDK, CPU Basic, free). This is v1's Space, created on 2026-01-04. Since 2026-07-21, HF
  requires a paid plan to *create* a Docker or Gradio Space (hub-docs commit `34ee0f007d`, PR #2624).
  The account has no paid plan, so v2 is deployed into this existing Space.
- **v1 backup:** the tag `v1-final` on the Space repo (commit `486c1d68`, 1022 files, 729 MB),
  and a local snapshot in `data/v1_space/` (`make space-backup-v1`, 2026-11-06).
- **Fallback host:** Google Cloud Run (design §10, `make cloudrun-deploy`), used only if the Space
  cannot be rebuilt.

## Host check (can a free account rebuild the existing Space?)

| Date | Action | Result |
| --- | --- | --- |
| 2026-11-06 | `make space-push` (first v2 push, `lb2024` store) | commit `dd168937` accepted (64 files up, 1014 v1 files removed); build and start OK: runs at `dd168937` on `cpu-basic`. **A free account can rebuild the existing Space.** |

## Measured Space limits (Q4)

Hardware per the HF docs: 2 vCPU, 16 GB RAM, 50 GB non-persistent disk; the Space sleeps when idle
(v1's runtime reports `gcTimeout` 172800 s = 48 h).

| Measure | Value | How |
| --- | --- | --- |
| Download rate from the Dataset | 2.79 GB in 29.4 s, about 95 MB/s (first boot, 2026-11-06) | `/api/health` timings (`download_start`, `download_end`) |
| Preload | 10.0 s (35–44 s locally on the WSL drive) | `/api/health` `timings.preload_s` |
| Peak RSS | not exposed by the Space; to add to `/api/health` | |
| Search p95, one client | quick match 2.33 s (p50 1.74), trained finder 2.31 s (p50 1.99) — **misses G1 (< 1.5 s)** | `bench_discover.py --url`, 10 seeds |
| Search p95, two clients + 50-tile burst | 3.35–3.80 s per client (p50 2.53–3.22) — **misses G1 (< 3 s)** | `bench_discover.py --url --concurrency 2 --tile-burst 50` |
| Overlay tile p95, idle / busy | 0.30 s / 0.50 s (+205 ms) — **misses G1 (≤ +100 ms)**; 50 idle, 200 busy tiles, each from a fresh query | same run |
| Network round trip (`/api/health`) | p50 0.20 s, p95 0.27 s, from the author's machine | 15 requests |

## Startup decision (§3)

First request to first search answered, measured at the client (`make e2e-space COLD=1`):

| Run | Served at | First search | Server timings |
| --- | --- | --- | --- |
| 1 | 60.7 s | 69.4 s | download 42.5, preload 7.3, ready 49.9 |
| 2 | 53.0 s | 54.9 s | download 40.1, preload 2.0, ready 42.2 |
| 3 | 53.1 s | 54.6 s | download 39.8, preload 1.8, ready 41.7 |
| 4 | 61.4 s | 63.1 s | download 38.8, preload 12.2, ready 51.1 |
| 5 | 47.5 s | 49.2 s | download 36.0, preload 1.8, ready 37.9 |

Rule: all 5 runs ≤ 50 s → option 1 (load-then-serve); otherwise option 2 (default store + swap).

Measured 2026-11-06 with `scripts/space_coldstart.py` (API restarts, a lower bound for a wake from
sleep): first search 69.4, 54.9, 54.6, 63.1, 49.2 s. Container up after 10.7–13.2 s, download
36.0–42.5 s, preload 1.8–12.2 s.

**Decision:** option 2 (default store + one swap): no run is ≤ 50 s, two are over G1's 60 s. The
download dominates.

## Data path

- **Dataset:** [`marco-willi/sat-finder-v2-data`](https://huggingface.co/datasets/marco-willi/sat-finder-v2-data)
  (public; card: DINOv3 License for the features, Stadt Wien CC BY 4.0 for the imagery).
- **Store:** the `deploy.yaml` `store`, under `<schema_id>/` in the Dataset. Revision: `deploy.yaml`
  `dataset.revision`.
- At startup `app.py` downloads `<store>/**` at that revision into `/data/features/` (ephemeral),
  checks the schema id and the region layer, preloads, and serves.

## Deploy and rollback

- **Deploy v2:** `make space-push` (one commit: app files, `space/README.md` as `README.md`, and
  deletion of every other file in the Space).
- **Roll back v2:** push the previous `configs/deploy.yaml` (the Dataset keeps every revision).
- **Back to v1:** only by a git reset of `main` to `v1-final` (`make space-restore-v1` prints the
  commands; untested whether HF accepts the force-push). A restore commit is refused: the Space repo
  is capped at 1 GB and HF counts every file a commit brings in, even server-side copies of objects
  already in the history (v1 holds one 684.6 MB file). Tried 2026-11-06: re-upload refused, full
  copy refused, chunked copies worked until the 684.6 MB file (one 16.5 MB chunk landed as commit
  `ce0cb1a5`).
- **Current state (2026-11-06):** the Space serves v2 on the `lb2024` store; the author chose to keep
  it.
- **Upload note:** the workspace lives on a Windows drive mounted into WSL. Hub uploads through Xet
  failed there with an I/O error while the Xet cache sat on that drive (`HF_HOME` is
  `data/HF_CACHE`). With `HF_XET_CACHE` on a Linux path the upload worked; the Makefile exports
  `HF_XET_CACHE ?= /tmp/hf-xet` for every Hub upload.
- **Published:** 2026-11-06, `original_large_patch16_dinov3_z18_w512c256_pca256_int8_1b37b786`
  (`lb2024`, 1434 files, 2.7 GB), revision `4d3d738bd91af42e9e80b380f9216b9a6c57a1e5`.

## Option 2 on the Space (2026-12-01)

Deployed as Space commit `e69a4600` (`make space-push`, working tree on top of `1066237`).

- **Default store:** 4 × 3 blocks in Favoriten (`default_blocks` in `configs/deploy.yaml`), 52.2 MB,
  same schema id and byte-identical codec files as the full store
  (`scripts/make_default_store.py` checks both, and that its blocks score identically). The image
  copies `data/default/` to `/app/default/`; `make space-push` uploads it as `data/default/<store>/...`.
- **Preset `sport_fields`** ("Try it: find sports fields"), showcase box in Favoriten. Its 55 labels
  (12 Like, 43 Not) lie inside the default area. They were made by a script that reviews cards the way a
  person would (Like = overlaps an FMZK "Sportfeld" polygon, Not = does not), not by hand.
  `scripts/make_preset.py` gate: of the first 12 cards inside the evaluation areas, **12/12** are sports
  fields on the full store and **9/12** on the default store (30 results there); the gate needs 8.
  The gate scores cards in all four evaluation areas, each against its own FMZK labels: a citywide
  showcase puts only ~3 % of its results in any one area.
- **Swap:** the loader trains the presets on the full store, then swaps it in under
  `SearchGate.exclusive()`.

### Cold starts, option 2 (`scripts/space_coldstart.py`, 2026-12-01)

API restarts, timed at the client; the first search is at the showcase centre (inside the default area).

| Run | Served (default store) | First search | "Try it" round | Full store |
| --- | --- | --- | --- | --- |
| 1 | 16.0 s | 16.3 s | 0.52 s, 30 spots | 97.5 s |
| 2 | 9.7 s | 10.2 s | 0.62 s | 68.5 s |
| 3 | 12.4 s | 12.6 s | 0.47 s | 45.6 s |
| 4 | 17.7 s | 18.0 s | 0.48 s | 83.1 s |
| 5 | 12.4 s | 12.8 s | 0.29 s | 52.3 s |

**G1 cold start met:** first search 10–18 s (option 1: 49–69 s), full store within 46–98 s (limit 5 min).
The time to "served" is container start-up; the default store is served 0.1 s after boot.

### Search latency on the full store (`bench_discover.py --url`, 10 seeds, 2026-12-01)

| Measure | 7a.3 (no gate) | Now (search gate) | G1 |
| --- | --- | --- | --- |
| one client, search p95 | quick 2.33 s, trained 2.31 s | quick 2.77 s, trained 2.54 s (p50 1.74 / 2.21) | < 1.5 s ✗ |
| two clients + 50-tile burst, search p95 per client | 3.35–3.80 s | 3.91–4.61 s (p50 2.97–3.76) | < 3 s ✗ |
| overlay tile p95 idle / busy | 0.30 / 0.50 s (+205 ms) | 0.35 / 0.47 s (+116 ms) | ≤ +100 ms ✗ |

The gate runs the two clients' searches one after the other, so each waits up to one round for the
other: per-client p95 grows, while tiles suffer less under load. Search time itself (p50 ≈ 1.7–2.2 s
on the Space vs 0.66–1.07 s locally on 2 pinned cores) is the remaining lever; the Space's CPU is
slower than the local one. Results: `data/eval/results/discover_c1_url.json`,
`discover_url_c2_optB.json`.

### Faster search (2026-12-02, Space commit `81b889c4`)

Same benchmark, same 10 seeds, full store. Every change returns the same results as before (checked
on the real store: identical candidates for both presets, quick match and all three selection modes),
except the solver, which reaches a more precise optimum of the same objective (preset top-12 unchanged
except one sports-field card; sports-field gate still 12/12 full, 9/12 default).

| Change | Where | Local effect (2 pinned cores) |
| --- | --- | --- |
| Candidates built lazily: exclusion of labelled boxes vectorised, `Candidate` objects only for what NMS reads | `proposals/components.py` `ranked`, `nms.py` `nms_ranked` | ~0.3-0.5 s less when there are ~30k components |
| Exact pruning of the scan: 64 PCA dims + Cauchy-Schwarz bound, full dot only where the threshold is reachable; off when > 35 % survive (the trained finder) | `features/codec_store.py` `unit_dots_above`, `retrieval/scan.py` | quick match scan ~2x faster |
| `finish` (sigmoid) only on patches above the dot threshold; 512-row cast chunks; blocks on 2 threads in block order | `retrieval/scan.py`, `codec_store.py` | ~0.1 s |
| gzip for JSON answers (a search answer is ~170 kB) | `app/api.py` | less transfer time |
| Classifier: Newton-CG with the exact Hessian-vector product instead of L-BFGS-B | `retrieval/linear.py` | fit 0.45 s -> 15 ms |
| Background sampling: cached valid-patch lists, only drawn blocks visited (same draws) | `features/store.py` `sample_patches` | 27 -> 5 ms |

| Measure (p95) | 2026-12-01 | Now | G1 |
| --- | --- | --- | --- |
| one client, quick match | 2.77 s | **1.24-1.25 s** (p50 0.96) | < 1.5 s ✓ |
| one client, trained finder (incl. training) | 2.54 s | **1.54-1.60 s** (p50 1.40-1.43) | < 1.5 s ✗ (just) |
| two clients + 50-tile burst, per client | 3.91-4.61 s | **2.04-2.53 s** | < 3 s ✓ |
| overlay tile idle / busy | 0.35 / 0.47 s (+116 ms) | 0.36 / 0.38 s (+21 ms) | ≤ +100 ms ✓ |

Two runs of the one-client benchmark; one earlier run on another Space restart was ~25 % slower
overall (the host's speed varies). A trained round on the Space is ~0.9-1.0 s of scan (no pruning
helps there: prefixes of 64-160 dims were all slower than the plain scan), ~0.1 s training, and
~0.15-0.2 s round trip from the test machine. Results: `data/eval/results/discover_c1_fast4{a,b}_url.json`,
`discover_c2_fast4_url.json`.

### First-minute path (`make e2e-first-minute URL=<space> COLD=1`, 2026-12-02)

`scripts/e2e_first_minute.py` (a separate script rather than a third part of `e2e_ui.py`, whose
scenario needs the Donaukanal, outside the option-2 default area): open -> close the intro -> "Try it"
-> click the first result on the map -> one more Like and two Not in the gallery -> the status line
names the trained finder. Timed from page-ready; G1 limit 60 s.

| Run | Store | Try it | quick match | trained finder (total) |
| --- | --- | --- | --- | --- |
| warm | full | 1.2 s | 2.7 s | **5.95 s** |
| right after a restart | default (loading) | 0.3 s | 1.2 s | **2.81 s** |

**G1 first-minute path met.** The run also caught a 404 on every visit: the page loaded the local
OpenSeadragon copy first, which exists only in the devcontainer; the pinned CDN copy is now first and
the local one the offline fallback.

## Vendored skills

`hf-cli` (generated from `huggingface_hub` 2.4.0) and `huggingface-spaces` (HF marketplace) are in
`.agents/skills/`.
