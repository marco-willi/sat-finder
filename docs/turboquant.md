# TurboQuant (optional codec) — what is implemented

Source: Zandieh, Daliri, Hadian, Mirrokni, *TurboQuant: Online Vector Quantization with Near-optimal
Distortion Rate*, arXiv:2504.19874 (read for this step; the reference repository `0xsero/turboquant` is
GPL-3.0 and built for LLM KV caches, so it was used only to cross-check ideas, no code was copied).

## Algorithm 1, `TurboQuant_mse` (the part implemented)
For a unit vector `x ∈ S^{d-1}` and a bit width `b`:
1. **Rotate**: `y = Π x` with `Π` a random orthogonal matrix (QR of a Gaussian matrix, fixed seed). `y` is
   uniform on the sphere, so each coordinate follows the Beta density
   `f(t) = Γ(d/2) / (√π Γ((d−1)/2)) · (1 − t²)^((d−3)/2)` on `[−1, 1]` (≈ `N(0, 1/d)` for large `d`),
   and distinct coordinates are nearly independent.
2. **Scalar-quantise every coordinate** with the optimal (Lloyd–Max) `2^b`-level quantizer for that density:
   a 1-D k-means whose solution has boundaries at midpoints of consecutive centroids. The codebook depends
   only on `(d, b)` and is computed once (iterated Lloyd–Max on a fine grid of `f`).
3. Store the `b`-bit index of every coordinate (**`b·d` bits per vector**) plus, in this implementation, the
   vector norm (float16, 2 bytes) so vectors that are not unit length (e.g. after PCA) can be handled.
4. Dequantise: look up the centroids (and multiply by the norm); the paper rotates back with `Πᵀ`.

Paper's distortion for unit vectors, `D_mse = E‖x − x̃‖²`: ≈ 0.36, 0.117, 0.03, 0.009 for `b = 1, 2, 3, 4`
(upper bound `√3π/2 · 4^{-b}`); for `b=1,2` and large `d` the centroids are `±√(2/π)/√d` and
`{±0.453/√d, ±1.51/√d}`. `tests/features/test_turboquant.py` checks all of these numbers.

## How it is used here
* The rotation is its own pipeline stage (`rotate`); the quantizer (`tq`) does steps 2–3. Because `Π` is
  orthogonal, **cosine similarities and dot products are identical in the rotated space**, so search,
  the classifier and the heatmap run directly on the dequantised *rotated* vectors and `Πᵀ` is never
  applied online (it is applied only to compute reconstruction metrics in the original space).
* Codecs: `tq4_1024` (514 B/patch), `tq3_1024`, `tq2_1024`, and `pca256_tq4` (PCA first, 130 B/patch).
* Decoding is table lookup (`centroids[idx] · norm`); the 4-bit and 2-bit paths unpack with byte shifts
  and masks, other widths with `np.unpackbits`.

## Not implemented
`TurboQuant_prod` (Algorithm 2: an MSE quantizer at `b−1` bits plus a 1-bit QJL sketch of the residual, which
makes inner-product estimates *unbiased*). MSE-optimal quantizers are biased for inner products (shrinking
them by a factor that depends on `b`), but that bias is a near-constant factor and does not change a
ranking, which is all retrieval needs. If the benchmark shows ranking errors that look like bias, Algorithm 2
is the next thing to try.
