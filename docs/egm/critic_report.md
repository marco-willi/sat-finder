# Goldfish Review Report (Stage 7: Critic Review)

**Target:** `/workspace/docs/designs/publish_demo.md` (lines 1-778: the feature specification, from the top of the file up to but not including `## Detailed Implementation Plan`)

**Standard:** `/home/vscode/.claude/plugins/cache/egm/egm/0.1.0/resources/document_standards/feature-spec-standard.md` (used by the design and structural reviewers; the style reviewer had no standard)

**Baseline context:** `/workspace/AGENTS.md`, `/workspace/.pi/plans/PLAN_IMPLEMENTATION.md`

## Reviewer Status

| Reviewer | Status | Raw findings |
| --- | --- | --- |
| `egm-design` | completed | 15 (0 Blocker, 9 Major, 6 Nit) |
| `egm-structural` | completed | 11 (1 Blocker, 4 Major, 6 Nit) |
| `egm-style` | completed | 28 (0 Blocker, 10 Major, 18 Nit) |

All three reviewers finished on the first attempt, so none had to be retried.

**After deduplication:** 54 raw findings became 43: 1 Blocker, 20 Major and 22 Nit. When reviewers gave the same issue different severities, the merged finding takes the highest one, and the finding says so. Each finding lists the IDs of the raw findings it came from.

Coverage of the standard: both the structural and design reviewers found every section the standard requires (Problem, Goals/Non-Goals, Architecture, Alternatives). Only the Risks section falls short (see M-09).

---

## Prioritized Findings (Blockers -> Major -> Nits)

### 🔴 Blockers

#### B-01 Rejected alternatives are attributed to "the author" with no linked record - Severity: Blocker
* **Reviewer Lens:** `egm-structural`, `egm-design`, `egm-style` (structural-1-1, design-1-8, style-1-23)
* **Affected Scope:** Lines 534-726. The pattern appears at 540-541, 548-549, 556, 563, 572, 583, 593, 602, 615, 624, 635, 643, 652, 665, 672, 679, 687, 695, 705 and 714.
* **Discrepancy Description**: Every rejection from A to S2 opens with "Rejected by author:". None links an issue, discussion, PR or decision record. Some entries have little technical reasoning after the attribution:
  * F (583): "out of scope for now".
  * N (665-666): "dropped for now, 2026-11-05", with the actual reasoning left in the brief.
  * A (540-541): the cost of a full rebuild and of re-validating every number is not weighed.
* **Rationale & Recommendation**: The Alternatives Rule says rationales "must not attribute a rejection to a maintainer without linking their issue, discussion, or PR". The document breaks this rule about 20 times. The reviewers disagreed on severity: structural rated it Blocker, design Major, and style Nit (as filler wording). It is kept as a Blocker because it breaks a "must" in the standard.
  * Remove the attribution and state the concrete trade-off, or link the matching decision entry in `concepts_brief.md`.
  * For F, give a cost or budget figure.
  * For N, move the Cons text (662-664) into the rationale.
  * For A, weigh the cost of a rebuild against the benefit to the showcase.

---

### 🟡 Major

#### M-01 The G1 publish gate has no measurement protocol or ground truth - Severity: Major
* **Reviewer Lens:** `egm-design`, `egm-style` (design-1-1, style-1-4)
* **Affected Scope:** Lines 76-91, 145-150, 165-166 and 275-277.
* **Discrepancy Description**: The criterion "One click on a pool... at least 7 of the top 10 are pools in at least 3 of the 4 areas" leaves several things undefined:
  * which pool is clicked, how many seeds are run, and how the results are combined (each, median or mean);
  * whether a real pool flagged *not visible* counts as a hit;
  * what "results" means (gallery candidates after NMS, or patches).

  "Pools" and "correct" are not tied to the `swimming_pool_visible` ground truth that section 1 creates. The showcase criterion "8 of the first 12 gallery cards are correct" runs in the default area, which may not be one of the labelled areas, so there is no judge.
* **Rationale & Recommendation**: G1 blocks publishing, and Q6 already expects it may fail. If a lucky click can pass the gate, the gate cannot be trusted.
  * Define the protocol: N fixed visible-pool seeds per area, median P@10 >= 0.7, and how not-visible pools are handled.
  * Define a hit as a result that overlaps a `swimming_pool_visible` object.
  * Either label the default area (or make it overlap an evaluation area), or state that the showcase is checked by hand and by whom.
  * Use the same wording in G1 and CUJ 1.

#### M-02 Stage 2 (multiple classes and cached weights) contradicts itself - Severity: Major
* **Reviewer Lens:** `egm-design` (design-1-2)
* **Affected Scope:** Lines 100-106, 391-394, 414-453, 611-617 and 647-654.
* **Discrepancy Description**: The reasoning about stage 2 conflicts with the goals:
  * G4 and section 6 make both stages required before publishing.
  * Alternative I is rejected partly because it "moves the saved-weights work (G4 stage 2) into the publish path", but G4 already puts that work in the publish path.
  * Alternative M argues that a one-minute visit uses at most one class, yet the multi-class list and the weight cache are still required before publishing.

  The cache saves only a 0.2-0.5 s training run (521-522). It also adds a trust boundary, a determinism test and a fourth cache.
* **Rationale & Recommendation**: The standard asks for rejection reasons based on concrete trade-offs, and here the reasons contradict the goals. Either give a user-visible reason why stage 2 must ship before publishing, or move stage 2 after publishing and correct the reasoning in Alternatives I and M.

#### M-03 Client-supplied cached weights are trusted - Severity: Major
* **Reviewer Lens:** `egm-design` (design-1-3)
* **Affected Scope:** Lines 366-368 and 421-443.
* **Discrepancy Description**: The server uses `model.w`/`b` whenever the hashes sent with them match. Those hashes are built only from values the client also supplies or can read from `/api/info`, so a client can forge them. The spec does not cover two points:
  * **Input validation:** whether `w` is checked for length D, finite values and bounded size.
  * **Cache key:** whether the shared LRU result-cache key includes the weights. If it does not, two visitors with the same labels can be served each other's results, including results computed from tampered weights.
* **Rationale & Recommendation**: This is a public, unauthenticated endpoint, and the spec gives no security analysis of it.
  * Treat the weights as untrusted input and validate their shape and finiteness.
  * Put a weight digest in the result-cache key, or bypass the shared cache when weights are supplied.
  * Add a security risk entry (see M-09).

#### M-04 The background loader competes with visitor searches during the cold-start window - Severity: Major
* **Reviewer Lens:** `egm-design` (design-1-4)
* **Affected Scope:** Lines 79-91, 182-186, 303-319 and 354-357.
* **Discrepancy Description**: After a wake-up, three CPU-heavy jobs run outside the search executor on the same 2 cores:
  * `snapshot_download` of 2.8 GB;
  * a preload of the 2.8 GB payload into RAM (35-44 s locally);
  * a retrain of every preset on the full store.

  These run during the first 5 minutes after a wake-up, which is exactly when the recruiter path (CUJ 1 and 2) runs. The 1.5 s p95 target and the "never wait" rule are argued only for the steady state. The assumption that a search "gets both BLAS threads" (354-357) does not hold while loading. The preset retrain may also be unnecessary, since the same schema, `default_blocks`, seed and block files should give the same classifier.
* **Rationale & Recommendation**: The main scenario, a cold wake-up, is the one case the performance claims do not cover.
  * State that G1 p95 is measured during `loading` as well as `full`.
  * Throttle the loader: limit its threads, lower its priority, or preload in chunks that yield to searches.
  * Drop the preset retrain or justify it.

#### M-05 Unstated constraints on preset geometry and preset negatives - Severity: Major
* **Reviewer Lens:** `egm-design` (design-1-5)
* **Affected Scope:** Lines 308, 321-327, 334-341 and 374-385.
* **Discrepancy Description**: Two assumptions are implied but never stated:
  * **Preset location:** presets are trained at boot on the default store, so every preset box, every hit patch and the showcase fly-to box must lie inside `default_blocks`.
  * **Negative sampling:** preset background negatives are sampled only from about 8 km² of `default_blocks`. That area may lack land-cover types such as the Danube, vineyards, forest and rail yards, yet the classifier is applied to all of Vienna and evaluated on four other areas. Alternative I is rejected on stability grounds only, and the accuracy side of this trade-off is never discussed.
* **Rationale & Recommendation**: These hidden assumptions decide whether the showcase and the G1 accuracy criterion can pass.
  * Add a build-time or startup check that every preset geometry lies inside `default_blocks`.
  * Measure how much accuracy is lost by drawing negatives only from the default area, or choose a background block set spread across the city.

#### M-06 No fallback if unmeasured Space limits miss the G1 targets - Severity: Major
* **Reviewer Lens:** `egm-design` (design-1-6)
* **Affected Scope:** Lines 85-89, 151-154, 497-499 and 732-738.
* **Discrepancy Description**: The 60 s cold-start target, the 5-minute full-city target and the 1.5 s p95 all depend on free-Space behaviour that has not been measured (Q7). The local p95 is already 1.0-1.2 s on pinned cores, and CPU Basic vCPUs are shared or hyper-threaded, so there is little margin. The spec plans a measurement (the `lb2024` Space trial) but no response if a target fails.
* **Rationale & Recommendation**: The standard asks for constraints together with their mitigations. For each target, define a fallback ladder before the summer rebuild, for example: a smaller default image, z17, a smaller full area, relaxed targets, or paid hardware. Alternative F currently rules out paid hardware as "out of scope for now".

#### M-07 The swap contract does not cover registered overlays or heat-tile requests in flight - Severity: Major
* **Reviewer Lens:** `egm-design` (design-1-7)
* **Affected Scope:** Lines 316-318, 369-372 and 466-469.
* **Discrepancy Description**: The swap clears the classifier cache and the heat-tile cache. A tile request for a query registered before the swap then has two possible outcomes, and both are wrong:
  * it fails, so the overlay breaks; or
  * it retrains the classifier in FastAPI's thread pool, outside the single search worker. That breaks the claim that tiles cost "milliseconds" and that heavy work goes through the queue.
* **Rationale & Recommendation**: The swap is a key correctness step (Alternative G was rejected to keep it clean), so its contract should cover overlays. Specify that:
  * tile URLs carry the store version;
  * a request for an old version returns a status code that makes the viewer re-register through the queue;
  * tile handlers never train.

#### M-08 Licensing of the published DINOv3 embeddings is not addressed - Severity: Major
* **Reviewer Lens:** `egm-design` (design-1-9)
* **Affected Scope:** Lines 220-221, 235, 292 and 742-744.
* **Discrepancy Description**: The plan publishes DINOv3-derived embeddings for all of Vienna as an HF Dataset. The licensing NFR covers only the Stadt Wien imagery and labels (CC BY 4.0). It does not cover:
  * the DINOv3 model licence and whether it allows redistributing model outputs;
  * whether the Dataset is public or private;
  * where the CC BY attribution appears on the Dataset card.
* **Rationale & Recommendation**: This is a legal risk that could block the release, and it has no mitigation or owner. Add a licensing item: check the DINOv3 terms for derived features, decide public, private or gated, and add the attribution to the dataset card.

#### M-09 Risks are incomplete, with no mitigations and no security section - Severity: Major
* **Reviewer Lens:** `egm-structural` (structural-1-2); related to M-03 and N-10
* **Affected Scope:** Lines 511-528 and 730-749.
* **Discrepancy Description**: "Technical risks" is an unnumbered H3 placed after Technical Plan sections 1-9, not a top-level section. Some entries name a risk with no mitigation: disk space is "not yet measured" (513-516), and for re-anchored labels the text says it "cannot tell" (526-528). Security is not mentioned anywhere in scope, although the design raises several security concerns:
  * importing untrusted session JSON;
  * a client flooding the bounded queue with 503/retry loops;
  * cancellation keyed only on a client-supplied `client_id` (361-365);
  * client-supplied weights (437-443).

  Delivery risks (Q6, the pool gate failing; Q7, unknown Space limits) are listed only as open questions.
* **Rationale & Recommendation**: The standard's Risks and Limits section requires mitigations and security implications.
  * Promote the risks to an H2 "Risks & Mitigations".
  * Give every entry a mitigation.
  * Add a security subsection.
  * Cross-reference Q6 and Q7.

#### M-10 "Decision A" and "decision B" are used but never defined - Severity: Major
* **Reviewer Lens:** `egm-structural`, `egm-style` (structural-1-3, style-1-8)
* **Affected Scope:** Lines 303, 334-335, 400, 441-442, 452 and 526.
* **Discrepancy Description**: Both terms come from the concepts brief and are never defined in this document. They also clash with the labels "Alternative A" and "Alternative B" (534 and 543), which mean something unrelated. The baseline plan numbers its own decisions 1-16, so a reader who looks there finds nothing either.
* **Rationale & Recommendation**: A fresh reader will confuse the two kinds of label. Define both decisions in one place, for example a short Decisions list after Open Questions with links to the brief. Alternatively, rename them (for example "D-presets" and "D-reanchor").

#### M-11 Additional Resources and Future Improvements sit under the NFR section - Severity: Major
* **Reviewer Lens:** `egm-structural` (structural-1-4)
* **Affected Scope:** Lines 753 and 765.
* **Discrepancy Description**: Both are H3s, so by heading level they belong to "Non-Functional Requirements" (H2, line 730). Only a horizontal rule (751) separates them from it.
* **Rationale & Recommendation**: This breaks the heading hierarchy, and a generated table of contents would show both under NFR. Promote both to H2.

#### M-12 Alternative T is an open decision placed among the rejected alternatives - Severity: Major
* **Reviewer Lens:** `egm-structural`, `egm-style` (structural-1-5, style-1-24)
* **Affected Scope:** Lines 112-114, 135-154 and 719-726.
* **Discrepancy Description**: Alternative T ("Merge the v1 and v2 git histories") ends with "Reason for Rejection: Not rejected." It is the open G6 choice between merging and archiving, but that choice is missing from Open Questions. "v1's history is small" is also vague. Style rated this Nit and structural Major; it is kept as Major.
* **Rationale & Recommendation**: The entry breaks the Alternatives template and hides an open item. Add a Q-entry for the merge or archive choice, remove T from Alternatives (or present it as deferred to G6), and give the commit count if size matters.

#### M-13 The water AP figures are not traceable and overstate the gap - Severity: Major
* **Reviewer Lens:** `egm-style` (style-1-1)
* **Affected Scope:** Lines 49-51, repeated at 146.
* **Discrepancy Description**: The text says plain similarity reached "a water AP of 0.21 (0.32 with centring), against 0.81 for the classifier at 20 labels". Neither 0.21 nor 0.32 appears in the baseline. The baseline gives a centred prototype figure of 0.142 (B.5) and a classifier figure of 0.82 at n = 20 for `pilot` only; the other three areas reach 0.23-0.33.
* **Rationale & Recommendation**: Comparing against the best area alone overstates the gap. Name the area, store, n and seeds, give the classifier spread across all four areas, or cite the source file.

#### M-14 The three container claims are presented as checked, but no check is shown - Severity: Major
* **Reviewer Lens:** `egm-style`, `egm-design` (style-1-2, design-1-13)
* **Affected Scope:** Lines 62-65 and 491-493.
* **Discrepancy Description**: Lines 63-65 say the three claims "are checked against the code in the Technical Plan". Sections 2 and 8 only describe the fixes ("The Dockerfile already asks for it") and never report a check. Design rated this Nit and style Major; it is kept as Major.
* **Rationale & Recommendation**: The claims are stated as fact while the caveat says they are unverified. Cite file and line numbers or the observed failure and drop the caveat, or mark the claims as unverified.

#### M-15 It is unclear whether one G1 criterion or all of them decide the publish gate - Severity: Major
* **Reviewer Lens:** `egm-style` (style-1-3)
* **Affected Scope:** Line 76 compared with lines 89-91.
* **Discrepancy Description**: Line 76 publishes "only when every criterion in G1 passes". Lines 90-91 call the scripted recruiter run "the pass/fail check for publishing".
* **Rationale & Recommendation**: A reader cannot tell what decides the gate. State that the script is one of the five checks, or say which checks it covers.

#### M-16 "Tile requests never wait behind a search" cannot be measured - Severity: Major
* **Reviewer Lens:** `egm-style` (style-1-5)
* **Affected Scope:** Line 86, repeated at 732-733.
* **Discrepancy Description**: The base-map half of the claim holds by construction, because the browser fetches base tiles directly from WMTS. The overlay half is only checked by a benchmark (715-717).
* **Rationale & Recommendation**: Restate the criterion as a measurable bound, for example "overlay tile p95 < X ms while a search runs", and drop the base map from the criterion.

#### M-17 "Usable within 60 s" is not defined - Severity: Major
* **Reviewer Lens:** `egm-style` (style-1-6)
* **Affected Scope:** Lines 87 and 734.
* **Discrepancy Description**: "Usable" has no definition, although section 3 already defines measurable states: `/api/health` phase `default`/`full` and the boot-to-ready timings.
* **Rationale & Recommendation**: Define the criterion in those terms, for example "phase `default` reached and the first search answered".

#### M-18 "A first screen a non-expert understands without reading" cannot be measured - Severity: Major
* **Reviewer Lens:** `egm-style` (style-1-7)
* **Affected Scope:** Line 96.
* **Discrepancy Description**: The phrase cannot be tested and contradicts itself, since the plain labels in the list that follows must be read.
* **Rationale & Recommendation**: Replace the lead phrase with "A first screen with:" and keep the concrete list.

#### M-19 The basemap.at year stamp is given as both 2024 and 2025 - Severity: Major
* **Reviewer Lens:** `egm-style` (style-1-9)
* **Affected Scope:** Lines 120 and 663 compared with line 562.
* **Discrepancy Description**: The Non-Goals (120) and Alternative N (663) refer to masking a "2024" stamp. Alternative D (562) says basemap.at is the 2025 flight, with "2025" printed into the tiles.
* **Rationale & Recommendation**: These are contradictory facts about one source. Settle on the correct year and use it in all three places.

#### M-20 Alternative J is listed as rejected but was adopted - Severity: Major
* **Reviewer Lens:** `egm-style` (style-1-10)
* **Affected Scope:** Lines 103-105 and 619-627.
* **Discrepancy Description**: J ("Labels as the source, weights as a cache") is listed as rejected, but its own text says the pattern "was later chosen for visitor classes". G4 and section 6 adopt it.
* **Rationale & Recommendation**: A reader skimming the headings will be misled. Retitle J to name the part actually rejected (for example "Weights cache for presets"), or record the pattern as the chosen design.

---

### 🟢 Nits

#### N-01 Open questions are numbered Q1, Q2, Q6, Q7 - Severity: Nit
* **Reviewer Lens:** `egm-structural`, `egm-style`, `egm-design` (structural-1-6, style-1-16, design-1-14)
* **Affected Scope:** Lines 137, 140, 145 and 151.
* **Discrepancy Description**: Q3-Q5 are missing and the gap is not explained.
* **Rationale & Recommendation**: Renumber, or note that Q3-Q5 were settled in the brief.

#### N-02 The label "Alternative S2" breaks the A-T lettering - Severity: Nit
* **Reviewer Lens:** `egm-structural`, `egm-style` (structural-1-7, style-1-25)
* **Affected Scope:** Line 708.
* **Discrepancy Description**: S2 is the only alternative with a suffixed label.
* **Rationale & Recommendation**: Re-letter the alternatives, or use S1/S2 consistently.

#### N-03 Stage 1 and Stage 2 headings do not match - Severity: Nit
* **Reviewer Lens:** `egm-structural` (structural-1-8)
* **Affected Scope:** Lines 391-394 and 414.
* **Discrepancy Description**: Stage 2 has a bold pseudo-heading, but Stage 1 has no label.
* **Rationale & Recommendation**: Use matching H4 headings for both stages.

#### N-04 Script names and the preset path differ between the diagram and the prose - Severity: Nit
* **Reviewer Lens:** `egm-structural` (structural-1-9)
* **Affected Scope:** Lines 226-237, 321-322 and 376-377.
* **Discrepancy Description**: The diagram names `make_default_store.py` and `presets/*.json`. The prose says only "a new script" and gives the path as `configs/presets/<name>.json`.
* **Rationale & Recommendation**: Name the script in the prose and use one path in both places.

#### N-05 Alternative S2 depends on the Verification Plan, which is outside the spec - Severity: Nit
* **Reviewer Lens:** `egm-structural` (structural-1-10)
* **Affected Scope:** Lines 715-716 (referring to about line 1548).
* **Discrepancy Description**: The rejection of S2 relies on a check defined after `## Detailed Implementation Plan`, outside the feature specification.
* **Rationale & Recommendation**: Restate the check here (search p95 under a 50-tile burst, and the pass threshold) so the spec stands on its own.

#### N-06 Line 176: the label count is ambiguous and the line is too long - Severity: Nit
* **Reviewer Lens:** `egm-structural`, `egm-style` (structural-1-11, style-1-28)
* **Affected Scope:** Lines 172-176.
* **Discrepancy Description**: "After the fourth label" leaves unclear whether the seed click counts as a label; the baseline rule is 2 Like + 2 Not. Line 176 is also about 105 characters long, while the rest of the document wraps at about 80.
* **Rationale & Recommendation**: Write "once there are 2 Like and 2 Not labels" and re-wrap the line.

#### N-07 The bound on swap wait time is understated - Severity: Nit
* **Reviewer Lens:** `egm-style`, `egm-design` (style-1-22, design-1-10)
* **Affected Scope:** Lines 354-360 and 517-521.
* **Discrepancy Description**: "At most one search round (about 1 s)" ignores three things:
  * the local p95 of 1.2 s;
  * the training time added in the worst case;
  * the one-slot wait queue. If the lock is not taken in strict arrival order, the swap can wait behind the queued search too, or keep losing to new searches.
* **Rationale & Recommendation**: State the lock-ordering assumption (does the swap jump the queue?). Then either bound the wait realistically (about 1.2-1.7 s) or bound it at two rounds.

#### N-08 The single-worker requirement is not stated - Severity: Nit
* **Reviewer Lens:** `egm-design` (design-1-11)
* **Affected Scope:** Lines 348-360.
* **Discrepancy Description**: "At most one search runs at a time" holds only within one process. With more than one uvicorn worker, each would preload 2.8 GB and run its own search executor.
* **Rationale & Recommendation**: State workers=1 as a deploy invariant.

#### N-09 Session geometry omits the block-grid origin - Severity: Nit
* **Reviewer Lens:** `egm-design` (design-1-12)
* **Affected Scope:** Lines 396-406.
* **Discrepancy Description**: Hit patches stored as block-relative indices also depend on the grid origin and extent of `vienna_full_<year>`, which "geometry" does not include.
* **Rationale & Recommendation**: Add the grid origin to `geometry`, or store hit patches in global patch coordinates.

#### N-10 Public endpoints have no request-size limits - Severity: Nit
* **Reviewer Lens:** `egm-design` (design-1-15); related to M-09
* **Affected Scope:** Lines 358-365.
* **Discrepancy Description**: The spec sets no limits on label counts, `aggregate` box area or the size of an "export all" import list.
* **Rationale & Recommendation**: The bounded queue limits how many searches run at once, not how expensive one request can be. Add request-size limits to section 4 and to the risks.

#### N-11 The latency figure does not name its statistic - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-11)
* **Affected Scope:** Line 21.
* **Discrepancy Description**: "0.7-1.1 s" does not say whether it is p50 or p95. The baseline gives p50 0.66/1.07 s and p95 1.0/1.2 s.
* **Rationale & Recommendation**: Write "p50 0.7-1.1 s, p95 1.0-1.2 s".

#### N-12 "Shipped" overstates the status of Phase 5 - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-12)
* **Affected Scope:** Lines 36-37.
* **Discrepancy Description**: The baseline lists Phase 5 as "not started", but the text says it "shipped" v1's regions.
* **Rationale & Recommendation**: Write "planned to ship".

#### N-13 The 2.3 s measurement has no conditions or source - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-13)
* **Affected Scope:** Lines 68-69 and 703-704.
* **Discrepancy Description**: A single measurement with no setup or source justifies the concurrency design and the rejection of Alternative S.
* **Rationale & Recommendation**: Name the setup (concurrency, cores, store) and where the result is recorded.

#### N-14 The pool counts do not state their colour-test threshold - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-14)
* **Affected Scope:** Lines 54-56, 538, 547 and 569.
* **Discrepancy Description**: The counts 71/178/166/90 are given with no threshold, and line 569 later refers to "the strict threshold".
* **Rationale & Recommendation**: State the threshold once, near line 55.

#### N-15 "Most intuitive" and "recognises at once" are subjective - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-15)
* **Affected Scope:** Lines 54, 539 and 541.
* **Discrepancy Description**: Both phrases are subjective judgments rather than facts.
* **Rationale & Recommendation**: Use "the lead example" or "the showcase example".

#### N-16 "Tens of MB" conflicts with "about 50 MB", and "shows off" is informal - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-17)
* **Affected Scope:** Lines 141-143, 225 and 326.
* **Discrepancy Description**: Line 141 gives the size as "tens of MB", while elsewhere the target is about 50 MB. "Shows off" is too informal for a spec.
* **Rationale & Recommendation**: Write "about 50 MB (section 3); chosen partly for demo appeal, which the README discloses".

#### N-17 "A clear message" is subjective - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-18)
* **Affected Scope:** Line 193, compared with line 401.
* **Discrepancy Description**: Section 6 already gives the specific rule: a message "naming both geometries".
* **Rationale & Recommendation**: Use that wording in the CUJ.

#### N-18 "Is queued" and "busy, retrying" describe the same state differently - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-19)
* **Affected Scope:** Lines 183-184 and 360.
* **Discrepancy Description**: CUJ 3 says the UI shows the search "is queued"; section 4 gives the viewer text as "busy, retrying".
* **Rationale & Recommendation**: Use one term and one UI string.

#### N-19 "Costs nothing" is hyperbole - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-20)
* **Affected Scope:** Lines 366-368.
* **Discrepancy Description**: A cache hit still costs a lookup.
* **Rationale & Recommendation**: Write "is answered from the cache without a block scan".

#### N-20 Unmeasured timings are stated as facts - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-21)
* **Affected Scope:** Lines 307 and 369-370.
* **Discrepancy Description**: "(~50 MB, <1 s)" for the preload and "(milliseconds)" per heat tile are not measured anywhere in the baseline.
* **Rationale & Recommendation**: Mark them as estimates, or cite a measurement.

#### N-21 Marketing language and an unsupported absolute claim - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-26)
* **Affected Scope:** Lines 660 and 685.
* **Discrepancy Description**: "A strong story" (660) is marketing language, and "A visitor gains nothing from comparing codecs" (685) is an unsupported absolute.
* **Rationale & Recommendation**: Write "Shows cross-city transfer" and "not relevant to the one-minute visitor path".

#### N-22 Grammar error: "a "export all"" - Severity: Nit
* **Reviewer Lens:** `egm-style` (style-1-27)
* **Affected Scope:** Line 418.
* **Discrepancy Description**: The article is wrong.
* **Rationale & Recommendation**: Write "an "Export all" action".

---

## Severity Summary

| Severity | Count (deduplicated) |
| --- | --- |
| 🔴 Blocker | 1 |
| 🟡 Major | 20 |
| 🟢 Nit | 22 |
| **Total** | **43** (from 54 raw findings) |

These findings have not been resolved, and the target document has not been changed.
