# Positional debiasing (Phase 3.2, INSID3-style)

## Source

Cuttano et al., *INSID3: Training-Free In-Context Segmentation with DINOv3*, CVPR 2026,
[arXiv:2603.28480](https://arxiv.org/abs/2603.28480). The reference code is
[visinf/insid3](https://github.com/visinf/insid3) (Apache-2.0). It was read only to cross-check details
the paper leaves open; no code was copied.

## The algorithm

**Observation.** When DINOv3 patch features are matched across images, patches tend to match patches
at the *same absolute position*, even when the content differs. The positional encodings leak into the
features. The paper finds this effect much weaker in DINOv2.

**Estimating the positional subspace** (paper §3, reference code `models/insid3.py`):
1. Run one image *without content* through the frozen backbone at the inference resolution
   (1024 × 1024 in the paper). Take the last-layer patch features `F (P, D)`. The paper uses
   Gaussian noise in input space. The reference code uses a black image (zeros, then ImageNet
   normalisation).
2. L2-normalise every patch feature. Then **centre every channel across the P positions** (reference
   code, `E − E.mean(positions)`; the paper does not mention this).
3. Take the SVD of the `D × P` matrix. The top-*s* left singular vectors `B (D, s)` span the positional
   subspace.

The paper reports that the subspace is stable: 1, 5 or 10 noise images, or low-content images (black,
white, gradients), give the same results (57.6–57.7 mIoU).

**Debiasing.** `F̃ = F (I − B Bᵀ)` for both sides of a match, followed by L2 normalisation (reference
code). In INSID3 the debiased features are used for *cross-image* matching only. Intra-image clustering
keeps the original features.

**Rank.** *s* = 500 of D = 1024 (ViT-L at 1024 px), chosen by 3-fold cross-validation on COCO-20i
(paper Appendix B; also the reference code default). The reference README examples use 20. The gain
grows with *s*, saturates, then falls again (paper Fig. 7). The debiasing ablation on COCO-20i goes from
54.5 to 57.6 mIoU.

## Our setting differs

- **Input:** every stored 256 px tile is the *core* of its own 512 px window. So the stored patches sit
  at only 16 × 16 positions, all ≥ 128 px from the window edge. In INSID3 a patch can sit anywhere in a
  1024 px image.
- **Every query is cross-image:** a prototype from one tile is matched against all of Vienna. So the
  bias can hurt every search: a patch could match patches at the same position in *other tiles*.
- **Model:** the satellite-finetuned `vit_large_patch16_dinov3.sat493m` with its own normalisation,
  bf16.

## Measurement: is there positional bias in our features?

Setup: centred search-space unit vectors from 3,000 random tiles of all Vienna, averaged per position
inside the tile (= position in the model input).

| quantity | value |
|---|---|
| variance explained by position | **1.24 %** of the total (sampling noise alone: 0.03 %) |
| reproducibility (split-half correlation of the positional pattern) | 0.965 |
| shape | **radial**: largest at the tile edges (closest to the window edge), smallest in the centre |
| dimensionality | 4 directions hold 97 % of the positional pattern (1: 37 %, 2: 72 %, 8: 98.5 %) |

So the bias is real and very stable, but small and almost four-dimensional. It is small mainly because
of the satellite backbone, and only secondarily because of the 128 px context margin (see
[Why the bias is small](#why-the-bias-is-small-satellite-vs-general-dinov3)).

## Why the bias is small: satellite vs. general DINOv3

INSID3 was motivated by a strong positional bias in the general DINOv3. In our features it is ~1 %.
Notebook `notebooks/02-mw-positional-debiasing.ipynb` (Experiment 5) tests why. It compares
`vit_large_patch16_dinov3.sat493m` (our backbone) with the general `vit_large_patch16_dinov3.lvd1689m`
(web images, ImageNet normalisation) on **identical inputs** at our extraction geometry (512 px window,
256 px core). No debiasing is applied.

**Hypothesis.** In web photos, position predicts content (sky at the top, the subject in the centre), so
self-supervised training has a reason to keep absolute position in the last-layer features. In overhead
imagery, position carries no information about content, so the satellite model has no such incentive.

**Result: the general model is far more position-biased.**

| metric (same Vienna inputs) | sat493m | lvd1689m |
|---|---|---|
| variance explained by position, core 16 × 16 (96 random windows, split-half estimate) | 1.2 % | **7.5 %** |
| variance explained by position, full 32 × 32 window | 2.6 % | **21.6 %** |
| same-position bonus on water: pairs of water patches in different tiles, same in-tile position vs. mean | 0.029 | **0.099** |
| pixel-identical twins, tile stitched ×3, copies 0 and 2: mean cosine | 0.955 | **0.796** |
| twins: nearest neighbour in the other copy is the twin | 99.6 % | **89.5 %** |
| window shifted 256 px: patch still finds its own content | 98.9 % | **69.0 %** |

For the general model the bias changes *which* patch matches. For ours it essentially never does.

**Secondary factors:**
- **Context margin (setup): helps both models.** The positional component sits in a ring at the
  window edge, and the full window is 2–3× more biased than the core we store. Storing only the core is
  the right choice, and it matters much more for the general model.
- **Texture (content): matters only for the general model.** In the core, low-texture patches (water,
  plain roofs) give 10.5 % vs. 6.4 % for high-texture patches with `lvd1689m`. With `sat493m` both are
  ~1.2 %.

**Caveats:**
- The two checkpoints differ in more than data (training recipe, distillation, normalisation). The
  experiment isolates the *model*, not the training data alone.
- Natural photos, the general model's own domain, were not tested.
- **Blank canvases do not separate the models.** Mean self-similarity on a gray canvas is 0.546 for
  both over the full window. Bias measured on content-free inputs is a poor proxy for bias on real
  imagery. This is consistent with the low-content bases capturing the real pattern only loosely (table
  above).

**Consequences:**
- The [conclusion](#results) "no debiasing in the deploy codec" depends on the backbone. If we switch to
  a general DINOv3 checkpoint, or store patches near the window edge (larger core, or no context margin),
  re-measure the bias and re-evaluate debiasing.
- For `sat493m`, the remaining bias is visible only where content is weakest (open water), and it
  never changes nearest-neighbour matches in the notebook's within-image tests.

How much of the measured pattern the INSID3 bases capture (a random basis captures s/1024):

| basis (our backbone, 512 px window) | s = 4 | 20 | 64 | 500 |
|---|---|---|---|---|
| random | 0.002 | 0.02 | 0.06 | 0.49 |
| black image, all window positions (reference code) | 0.12 | 0.38 | 0.46 | 0.80 |
| Gaussian noise, all window positions (paper) | 0.13 | 0.56 | 0.65 | 0.85 |
| noise, core positions only | 0.33 | 0.46 | 0.53 | – (rank ≤ 255) |
| 5 low-content images, window | 0.25 | 0.42 | 0.64 | 0.87 |

The low-content bases point at the real bias, but only loosely. Covering a pattern that 4 real
directions explain takes them tens to hundreds of dimensions, and every extra dimension also removes
semantic signal.

## Our variant: an empirical positional basis

Because our tiling fixes every patch's window position, the bias can be **measured directly** on real
features. Average the (centred) unit vectors per in-tile position over many tiles; content averages
out. Then take the SVD of the centred `(positions, D)` mean matrix (`features/debias.py:
empirical_positional_basis`). It is fitted on 3,000 tiles from the blocks outside the pilot test area,
and 97 % of its energy lies in 4 directions.

## Implementation

| piece | where |
|---|---|
| basis from low-content images (backbone, GPU) and empirical basis | `src/satfinder/features/debias.py`, `scripts/positional_basis.py` → `<data>/debias/<name>.npz` |
| projection `x (I − B Bᵀ)` as a codec-pipeline transform (`debias`) | `src/satfinder/features/codecs/stages.py: Debias`; the basis is copied into the codec state, so stores are self-contained |
| variant axis (3.1) | a codec that debiases must declare `variant:` (enforced in `compressed_schema`). The schema id starts with the variant, and `require_compatible` rejects mixing it with `original` |
| benchmark variants | `configs/codec/dbn{4,20,64,500}_c1024_fp16` (noise), `dbb{20,500}_c1024_fp16` (black), `dbe{2,4,8}_c1024_fp16` (empirical). All are l2norm → debias → centring (full-rank PCA) → fp16, comparable with the centred raw store |
| tests | `tests/features/test_debias.py` |

Only the INSID3 projection is used, not its clustering and segmentation pipeline: our task is retrieval
over a city, not segmentation.

## Results

Pilot evaluation set (east = test, 260k patches). Baseline `fp16_1024` = the centred raw store, which
is the same pipeline without the debias stage. Results files: `data/eval/results/retrieval_debias.json`
and `classification_debias.json`.

**Retrieval (B.5 protocol, 20 prototype queries per category).** AP, and in brackets the top-100 overlap
with the baseline:

| variant | sport_field | tram_track | water_body |
|---|---|---|---|
| baseline (centred raw) | 0.290 | 0.058 | 0.142 |
| noise s = 4 / 20 / 64 | 0.291 / 0.292 / 0.295 | 0.058 / 0.059 / 0.060 | 0.142 / 0.142 / 0.141 |
| noise s = 500 | 0.305 (0.84) | 0.062 (0.73) | 0.135 (0.78) |
| black s = 20 | 0.296 (0.96) | 0.059 (0.95) | 0.146 (0.95) |
| black s = 500 | 0.292 (0.82) | 0.060 (0.75) | 0.156 (0.72) |
| empirical s = 2 / 4 | 0.291 | 0.058 | 0.141 / 0.142 |
| empirical s = 8 | 0.298 (0.91) | 0.061 (0.88) | 0.148 (0.89) |

**Classification (B.6 protocol, 10 seeds, the same seeds for every variant).** AP averaged over the three
evaluable categories:

| variant | classifier n = 1 / 5 / 20 | prototype n = 1 / 5 / 20 |
|---|---|---|
| baseline | 0.138 / 0.445 / 0.474 | 0.107 / 0.235 / 0.285 |
| noise s = 20 | 0.139 / 0.448 / 0.477 | 0.109 / 0.238 / 0.288 |
| noise s = 500 | 0.140 / 0.436 / 0.466 | 0.112 / 0.232 / 0.284 |
| black s = 20 | 0.139 / 0.445 / 0.475 | 0.108 / 0.239 / 0.291 |
| black s = 500 | 0.136 / 0.434 / **0.458** | 0.110 / 0.261 / **0.324** |
| empirical s = 4 | 0.138 / 0.445 / 0.474 | 0.107 / 0.236 / 0.286 |
| empirical s = 8 | 0.144 / 0.446 / 0.477 | 0.119 / 0.233 / 0.283 |

The only large effect is black s = 500 on `water_body`, and it goes in opposite directions: prototype
AP at n = 20 rises from 0.331 to 0.425 (seed sd ≈ 0.11), while classifier AP falls from 0.816 to 0.772
(sd 0.03).

**Conclusions.**
- Removing the *measured* positional bias (empirical, s = 2–4, 97 % of its energy) changes nothing:
  AP stays within ±0.001. With the satellite backbone and our tiling (only window-core patches are
  stored, ≥ 128 px from the edge) the bias is real but irrelevant for retrieval. The backbone is the
  main reason (see [Why the bias is small](#why-the-bias-is-small-satellite-vs-general-dinov3)).
- Small low-content bases (s ≤ 64) change AP by at most +0.005: noise level.
- Large bases (s = 500, the paper's setting) reorder the results considerably (top-100 overlap
  0.7–0.8) without improving them consistently. They help the prototype on some categories and hurt
  the classifier, which is the main tool in the app. Their effect is a generic change of the metric
  rather than removal of the positional bias: an s = 500 basis captures only 80–85 % of the measured
  pattern.
- **Decision: no debiasing in the deploy codec.** `pca256_int8` stays. The `debias` transform and the
  variant axis stay in the code as tested options.
