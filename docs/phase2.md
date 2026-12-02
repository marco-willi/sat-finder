# Phase 2 — results (learn from feedback)

The search now learns from the user's labels: a logistic-regression classifier on the patch embeddings
replaces the prototype once there are two positive and two negative examples, candidates can be shown
best-first, most-uncertain or most-diverse, and every iteration is stored with what the model did. **This
completes Milestone 1 (MVP)**; the acceptance criteria are checked below.

## What exists
| Step | Deliverable | Where |
|---|---|---|
| 2.1 | `LogisticRetriever` (weighted L2 logistic regression, scipy L-BFGS), training-set builder, `auto` fallback | `retrieval/linear.py`, `app/session_service.py` |
| 2.2 | `top` / `uncertain` / `diverse` selection on a spatially NMS-clean pool | `retrieval/selection.py` |
| 2.3 | Per-iteration `info` (retriever, training stats, selection), `compare()` + `/api/compare`, compare view | `annotations/`, `app/`, `static/v2/index.html` |
| – | Generic block scanner shared by both retrievers; classifier-aware heatmap with a training cache | `retrieval/scan.py`, `app/api.py` |

## Design
- **Features.** Unit-normalised patch embeddings (cosine geometry). Score = `sigmoid(w·x̂ + b)`, so scanning a
  block costs the same dot product as the prototype; the decision boundary is p = 0.5 (`min_prob`).
- **Training data.** Positives = the patches of every positive annotation (hit patches, or the patches under
  its box). Explicit negatives likewise. **Random background patches are implicit negatives** (4000 by
  default): almost everything is *not* the object, which is what lets the classifier work from a handful of
  labels (positive-unlabelled learning). If the object is very common some background is secretly positive;
  the class balance limits the damage.
- **Weights.** Class-balanced: positives and negatives each carry total weight 1; the user's negatives hold
  `lr_neg_share` (0.5) of the negative weight, the background the rest; every annotation counts equally however
  many patches it covers. (A first version gave each explicit negative weight 10 against 4000 background samples,
  so a labelled bridge was ignored — the real-data check below caught it; there is a regression test.)
- **Solver.** `scipy.optimize.minimize(L-BFGS-B)` on the weighted logistic loss with `lam/2·‖w‖²` and the
  features centred on the background mean (folded back into the bias). `lam = 1e-4` (at 1e-3 the synthetic
  confuser was not separated). No scikit-learn: it lives in the heavy offline group and the Space runtime must
  stay lean; a test cross-checks the solver against `sklearn.LogisticRegression` on the same objective.
- **`auto` retriever.** Prototype until ≥ 2 positive and ≥ 2 negative annotations, then the classifier
  (`fell_back` is recorded). `prototype` / `logistic` force one of them (the classifier works with one positive
  because of the background negatives).
- **Selection modes** all start from the same ranked, label-free, NMS-clean pool, so each returns candidates
  that are far apart and never labelled: `top` = best score; `uncertain` = mean patch score closest to the
  decision boundary (the scan reaches below the boundary to find them); `diverse` = greedy k-center on the
  candidates' mean embeddings starting from the best one.
- **Compare.** `compare()` runs both retrievers on the same labels and reports how many of the prototype's
  top-k (10/20/50) the classifier also lists (candidates match when their hit regions touch or their centres are
  < 48 px apart, one-to-one) and the Spearman correlation of matched ranks.

## Measurements (inner-city pilot, 0.92 M patches, raw fp16 1024-d, store preloaded, 2 BLAS threads)
| | |
|---|---|
| Training, 636 positive patches + 2 explicit negatives + 4000 background | 0.2 s (up to ~1.5 s in a first, badly conditioned run) |
| Fit alone, synthetic 1024-d: 50–1000 positives + 4000 background | 0.08–0.10 s; 10 000 background: 0.19 s |
| Full `discover` (train + scan all blocks + components + selection) | ≈ 2.5 s |
| `compare` (both retrievers) | ≈ 5 s |
| Backbone (DINOv3) invoked | never — everything runs on the stored embeddings |

**Quality — synthetic** (a positive class with two visual modes and a confuser closer to the mean prototype than
the true positives; patch-level average precision, mean of 10 seeds):

| explicit negatives | prototype | classifier |
|---|---|---|
| 0 | 0.45 | 1.00 |
| 1 | 0.60 | 1.00 |
| 2 | 0.60 | 1.00 |

**Quality — real pilot data** (qualitative; there is no labelled evaluation set before Step B.3): seeding on the
Donaukanal, accepting its four best candidates and rejecting a bridge and a roof, the classifier's map is clean
water with buildings suppressed, the labelled bridge scores p = 0.006 and the roof 0.001; the prototype map keeps a
faint tint over roofs. In the compare view the classifier generalises from the canal to ponds and lakes in parks,
while the prototype keeps returning more canal crops (agreement of the prototype's top-10 with the classifier's
top-10 was 50 %, rank correlation 0.41, in the e2e run).

## Milestone 1 acceptance (OVERALL_PLAN §9) — checked
| Criterion | Evidence |
|---|---|
| Select an object | click / Alt-drag boxes in the viewer (`scripts/e2e_ui.py`) |
| Retrieve geographically distinct candidates | spatial NMS; property test: no two candidates within the radius, in every selection mode |
| Annotate them | batch ✓ / ✗ / ? labelling in the gallery |
| Persist the session | localStorage + JSON export/import + SQLite mirror; reload restores it (e2e) |
| Retrain a lightweight classifier | `auto` switches after 2 ✓ + 2 ✗, trains in ≈ 0.2–0.5 s |
| Updated predictions without rerunning DINOv3 | the online runtime has no torch (`tests/test_online_imports.py`) |

## Verification
143 tests. New: solver vs sklearn; training-set weights; "one explicit negative has real influence"; classifier
beats prototype on the multimodal set; scan/threshold behaviour; selection modes (diverse covers all kinds and has
> 2× the mean pairwise distance of top-k, uncertain is closer to the boundary); fallback rule; `compare` metrics;
API (`/api/discover` new params, `/api/compare`, classifier heatmap trained once and cached across pans);
SQLite migration v4. Browser e2e (`scripts/e2e_ui.py`) additionally exercises the retriever switch, both selection
modes, the compare view and "Use classifier".

## Deviations / notes
- scikit-learn is **not** used (see Design); numerically equal objective, tested.
- Implicit background negatives and the class-balanced weighting are additions to the plan.
- `SessionParams.lr_neg_weight` (never released) became `lr_neg_share`; old sessions load (extra fields are ignored).

## Known limitations
- The classifier is linear on frozen features: objects that are not linearly separable from the background
  (e.g. mixed-material categories) will need Phase 3 features or a non-linear head.
- The background sample is random across the whole store: a very common category (e.g. "roofs") is partly
  mislabelled as negative; use more positives or raise the background count only with care.
- No held-out quality estimate inside the app; Phase B/4 provide the labelled benchmark.
- Compare opens a static two-column view (no labelling inside it).
