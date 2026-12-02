# Critic Review Report, Round 2 (final)

**Target:** `/workspace/docs/designs/publish_demo.md` (FeatureRange: lines 1-862, everything before `## Detailed Implementation Plan`)
**Stage:** EGM Stage 7 (Critic Review), round 2 of 2
**Reviewers:** `egm-design` (feature-spec-standard), `egm-structural` (feature-spec-standard), `egm-style` (no standard)
**Inputs:** round-1 findings in `/workspace/critic_report.md`; resolutions in `/workspace/goldfish_review_report.md`

## Reviewer Status

| Reviewer | Status |
| --- | --- |
| `egm-design` | completed |
| `egm-structural` | completed |
| `egm-style` | completed |

The synthesizer checked two claims against the source before ranking them. First, `docs/compression_benchmark.md:142` measures two BLAS threads inside one search, not two overlapping searches. Second, `src/satfinder/app/heat_tiles.py:129-141` builds a level-k tile recursively from 4^k blocks, with `MAX_K = 6`. Both claims hold.

## Round 1 status

The table uses the IDs from `critic_report.md`. Where reviewers disagreed, the table gives the stricter status and says who held it.

| ID | Status | Notes (target lines) |
| --- | --- | --- |
| B-01 | Resolved | Every rejection now states a trade-off (A 569-572, F 615-618, O 705-707). |
| M-01 | Resolved | The protocol is at 113-121. Small leftover: CUJ 1 (209-210) says "are pools", while G1 says "overlap an FMZK pool". See also new finding 6. |
| M-02 | Resolved (style: partly) | G4 and Alternative I agree now. Style notes that N's Cons (690-691) still argue "one class per visit", while G4 requires stage 2, and no visitor-facing reason is given. |
| M-03 | Resolved | Client weights are dropped (174, 659-667). |
| M-04 | **Partly resolved** (all three) | The loader-contention risk is at 779-782. G1 Search time (122-124) and the Performance NFR (811-815) still do not say that p95 also applies during `loading`. The C3 clause was not applied, so the risk trigger at 781 has nothing to measure against. |
| M-05 | **Partly resolved** (all three) | A5 settles negative sampling. The spec still does not require the showcase box and the preset labels to lie inside `default_blocks` under option 2. The rule exists only in plan item 27 (about line 1472). See new finding 4. |
| M-06 | **Partly resolved** (all three) | Cold start and disk now have fallbacks. If the Space search p95 misses 1.5 s / 3 s, there is still no fallback. `configs/deploy.yaml` already names `fallback_size: pca128_int8`, but the spec never names it. |
| M-07 | Resolved | 400-403. Design adds a residual Nit (new Nit 11). |
| M-08 | Resolved | 822-828, consistent with the C1 answer. |
| M-09 | Resolved | Risks & Mitigations is at 771-807. New finding 5 is a gap in it. |
| M-10 | Resolved | The labels are removed and a Terms list is added (41-65). |
| M-11 | Resolved | 837 and 849 are H2. |
| M-12 | Resolved | Now Q5 (198). |
| M-13 | Partly resolved (design, structural) | The area and source are named (78-80). The spread across the four areas (brief: 0.23-0.82) is still missing. Style counts this as resolved. |
| M-14 | Resolved | 93-95. |
| M-15 | Resolved, small regression | 106-109 and 131-133 are clear. §8 (548) still calls `scripts/e2e_ui.py` "The publish check" (structural). |
| M-16 | Resolved | 125-127. |
| M-17 | Resolved | 128-130. CUJ 1 (207) still says "the map is searchable" (Nit). The statistic is missing; see new finding 3. |
| M-18 | Resolved | 138. |
| M-19 | Resolved | 161, 593-594, 703-704. |
| M-20 | Resolved | 650-667. |
| N-01 to N-06 | Resolved | |
| N-07 | **Still open** (all three) | 439-440 and 783-785 still say "at most one round (about 1 s)". This conflicts with the measured p95 of 1.21 s (benchmark:136; target 22) and with the 1.5 s bound at 766/787. The order of `gate.exclusive()` against queued jobs is unstated. |
| N-08 | Resolved | 546-547, 802-804. |
| N-09 | Superseded by A4 | The stores share one grid (396-397). |
| N-10, N-11 | Resolved | |
| N-12 | **Still open** (all three) | Line 38 still says Phase 5 "shipped v1's two small regions". `PLAN_IMPLEMENTATION.md:4` says Phase 5 is planned. |
| N-13 | **Not resolved** | A source is now cited, but it measures a different case. Promoted to new finding 1. |
| N-14 | Partly open | 318-321 give the B5 defaults, but 83-85 do not point to them. "The strict threshold" (602) is undefined; it means the brief's ≥ 50 % row. |
| N-15 | Partly resolved | Line 570 still has "a visitor recognises at once". |
| N-16 | Partly resolved | Q2 (185) says "tens of MB"; 274, 398, 777 and 817 say about 50 MB. |
| N-17 | **Still open** | CUJ 4 (239-240) says "a clear message"; §6 (473) says "a message naming both zooms". |
| N-18 to N-20, N-22 | Resolved | |
| N-21 | Partly resolved | Line 726 still has "A visitor gains nothing from comparing codecs". |

**Settled decisions.** All three reviewers found A1-A5, C1 and B5 applied consistently. There are two gaps. CUJ 1 under A5 is unchecked (new finding 4). A3 has a side effect on the queue bound (new finding 5). Neither finding contests the decision.

## Summary

**New findings: 0 Blocker, 7 Major, 14 Nit.** Three round-1 Majors are still partly open (M-04, M-05, M-06). Four round-1 Nits are still open (N-07, N-12, N-14, N-17), and five are partly resolved (M-13, N-15, N-16, N-21, plus the M-15 regression).

## New findings

### Major

#### 1. The 2.3 s figure cites a measurement of a different case
* **Reviewers:** `egm-design`, `egm-structural`, `egm-style` (synthesizer verified)
* **Scope:** lines 97-99 (Problem) and 745-747 (Alternative T)
* **Issue:** Both places cite `compression_benchmark.md` B.8 for "two searches overlap → 2.3 s". B.8 (line 142) reports something else: "Two worker threads per process made it *slower* (2.3 s for all Vienna) because of BLAS oversubscription". That is one search split across two threads. The overlap case comes only from the brief's paraphrase (`concepts_brief.md:127`), with no setup given. The Problem statement and the rejection of T rest on this number.
* **Recommendation:** State what B.8 measured. Then either argue the overlap case from the oversubscription result, or add a real overlap measurement: two concurrent `bench_discover` clients on 2 cores, `pca256_int8`, full store. This also closes N-13.

#### 2. City-scale work still runs outside the single search worker
* **Reviewer:** `egm-design` (synthesizer verified heat_tiles.py)
* **Scope:** lines 430-434, 442-445, 453, 749-758
* **Issue:** "Heat tiles score one block each" is true only at k = 0. A level-k tile is built recursively from 4^k blocks (`heat_tiles.py:129-141`, `MAX_K = 6`). At city zoom the viewer requests coarse levels, so the first overlay scans most of the ~715 blocks inside FastAPI's thread pool, at the same time as the worker. Nothing dedupes these requests in flight. Two endpoints are also missing from the worker list: the new `POST /api/presets/<name>/discover` (453), a city-wide scan, and the legacy `POST /api/heatmap` (`api.py:231-279`), which is still publicly reachable. This undermines "at most one search gets both BLAS threads" (433-434), the G1 map bound and the rejection of Alternative U.
* **Recommendation:** State the real cost of k > 0 tiles. Then route cache misses through the worker, precompute the coarse levels inside the query-registration job, or cap the overlay at a minimum zoom. Add the preset discover endpoint to the worker list. Remove `/api/heatmap` from the Space build or route it through the worker. Re-argue U on these facts.

#### 3. The cold-start gate has no statistic and no start event
* **Reviewers:** `egm-design`, `egm-style`, `egm-structural` (start-event part, as a Nit)
* **Scope:** lines 128-133, 194-197, 207, 358-362, 813-814
* **Issue:**
  * G1 requires the first search "within 60 s of a wake-up" but gives no statistic. §3 picks option 1 when the p50 of 5 cold starts is ≤ 60 s, so option 1 can pass §3 while about half of wake-ups miss G1.
  * "Wake-up" is undefined: it could mean the first client request to the sleeping Space, or container boot. "First-minute path … under 60 s" (131-133) also has no start event.
  * If option 1 is chosen on `lb2024` and the summer store then misses at 7b.3, no route back to option 2 is stated.
  * The implied download budget is about 110 MB/s or more for 2.79 GB in about 25 s, because preload alone took 35 s (benchmark:133). The spec never states this budget.
* **Recommendation:** Define the clock start as the first request to the sleeping Space URL, measured at the client. Give G1 one statistic (for example p90, or all N runs) and use it in §3, CUJ 1 and the NFR, with a margin in §3. State that a miss at 7b.3 switches to option 2. Note the implied download rate.

#### 4. Under option 2, the showcase that CUJ 1 runs is never checked, and its location rule is missing
* **Reviewers:** `egm-design`, `egm-structural` (with M-05), `egm-style`
* **Scope:** lines 119-121, 183-188, 207-210, 387-388, 789-791
* **Issue:** In the first minute under option 2, the visitor gets the preset trained on the default store (387). The showcase check runs only on the full store (791). So the CUJ 1 claim "8 of the first 12 cards are pools" is unchecked for the state the visitor actually sees. The spec also never requires the showcase box and every preset label to lie inside `default_blocks`, and therefore the default area to overlap an FMZK-labelled area.
* **Recommendation:** This keeps A5. When option 2 is chosen, have `make_preset.py` run the 8/12 check on both stores, or narrow the CUJ 1 claim to the full store. Add the containment rule to Q2 or §5.

#### 5. A3 removed the queue bound, and the Abuse risk does not cover it
* **Reviewer:** `egm-design`
* **Scope:** lines 435-441, 798-801
* **Issue:** "At most one job per active tab" relies on a `client_id` that the client invents. A script that sends a fresh id with every request can grow the single-worker queue without limit. Honest traffic also makes waits grow linearly, with no timeout, so jobs can outlive the HF proxy timeout and still use the worker. The 200-label and 1 MB limits cap the cost of one request, not how many requests queue up.
* **Note on settled scope:** A3 ("skip superseded, no request refused") is settled. The reviewer proposed a queue-depth cap returning 503, which would reopen A3, so this report does not endorse it. The minimum fix within A3 is to name the unbounded queue in the Abuse risk entry as an accepted risk. A per-job staleness deadline, if the author accepts one, would also keep A3's no-busy-response rule.

#### 6. The one-click hit rule counts the seed pool itself
* **Reviewer:** `egm-design`
* **Scope:** lines 113-118
* **Issue:** A hit is "a top-10 result that overlaps a `swimming_pool_visible` object", and nothing excludes the clicked pool. Its own patches rank near the top, so the ≥ 0.7 gate effectively becomes ≥ 0.6 on other pools.
* **Recommendation:** Exclude results that overlap the seed object, from both the hit count and the denominator, or state that self-matches count and raise the threshold.

#### 7. Q3 can narrow the publish gate, but G1 does not say so and the replacement is undefined
* **Reviewers:** `egm-design` (Major), `egm-structural` (Nit), `egm-style` (Nit)
* **Scope:** lines 106, 113-121, 189-193, 325-328
* **Issue:** G1 says publishing needs "every criterion in G1" to pass (106). Q3 lets G1 be "narrowed to the showcase" if "the trained finder at 2 + 2 labels passes". That fallback has no threshold, no protocol, no hit rule and no place to record it. Q3 also cites quick-match AP (0.21-0.32) as evidence about a P@10 criterion, and the two metrics are not comparable.
* **Recommendation:** Write the conditional into G1: the same seeds and hit rule, median P@10 ≥ X in at least 3 of 4 areas, plus the showcase check. Say where a narrowing is recorded. In Q3, mark the AP figure as "AP, not P@10".

### Nit

1. **"Blocking start" contradicts its description** (358, 368, 617, 644 against 364-366). The server starts at once and answers 503 `starting`. Rename it, for example "load-then-serve" or "single-store start". (design, style)
2. **"Reason for Rejection" fields that do not reject** (O 705 "Deferred, not rejected", N 692, U 755-758). Line 159 says Graz was "Dropped" while O says "Deferred". Use "Outcome" or "Deferred" for these entries, and use one word for Graz. (structural, style)
3. **Step numbers from outside the spec** (106-109, 197, 325-328, 358, 645, 775, 807). Steps 5.5, 7a.3, 7b.1 and 7b.3 are defined only after line 863. Add a short gloss at first use. (style)
4. **"No request is refused" (440-441) against option 1's 503 `starting` (371).** Qualify the sentence with "once the store is ready". (structural)
5. **The centring benefit is not quantified** (47-48). Write "raises quick-match AP (water, pilot: 0.21 → 0.32)". (style)
6. **Retrain time is given three ways** (24, 145, 174, 494, 657, 665): "under a second", "0.2-0.5 s" and "well under a second". Use one figure. (style)
7. **§8 "The publish check"** (548) brings back the M-15 ambiguity. Write "the timing check of the publish gate". (structural)
8. **Re-registering after the swap** (400-403) works only because the query id will hash `len(store)`, and that is stated only in plan item 16. Say so in §3. (design)
9. **The z17 disk fallback** (773-775) changes the zoom. By rule 473 that refuses every saved session and forces a new extraction, pool gate and benchmark run. A smaller full area conflicts with "all of Vienna". State the cost, or rank this fallback below `pca128_int8`. (design)
10. **`tests/test_deploy.py` checks the wrong thing** (802-804). The Dockerfile `CMD` is `python app.py`, and `app.py:49` calls `uvicorn.run(app, ...)` with an app object, which already rules out more than one worker. Test `app.py` instead, or rely on that. (design)
11. **"An `aggregate` box" is undefined** (798-801). Write "a label box of at most 4 × 4 blocks". (design)
12. **The diagram is misaligned** (268-283). The ONLINE column's bars are ragged, `HF Dataset ───┤` reads as if both sources feed one loader, and lines 273 and 371 exceed the ~80-column wrap. (structural)
13. **Horizontal rules are used inconsistently** (7, 769, 835, 861). (structural)
14. **CUJ wording leftovers.** CUJ 1 (207, 209-210) says "map is searchable" and "are pools"; align it with G1's "first search answered" and "overlap an FMZK pool". (structural, style)

## Verdict

This is a pass with changes. No Blocker remains, and the document now meets the feature-spec standard's required sections, Alternatives Rule and Risks rule. The revision resolved most of round 1. The remaining problems sit in the publish gate and the concurrency argument:

* The publish gate is under-specified: no cold-start statistic (3), a self-match in the hit rule (6), an undefined Q3 narrowing (7), and an unchecked option-2 showcase (4).
* The concurrency argument rests on a mis-cited number (1) and leaves coarse tiles and two endpoints outside the worker (2).
* M-04 and M-06 are still partly open.

This was the final audit round, so the 7 new Majors and the 3 partly open round-1 Majors go to the author for resolution before implementation sign-off. Findings 5 and 4 touch A3 and A5; the recommendations above stay within those decisions.
