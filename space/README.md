---
title: sat-finder v2
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
license: mit
short_description: Click an example, find similar places across Vienna
---

# sat-finder v2

Click an example in Vienna's aerial imagery, such as a swimming pool, and the app ranks similar places
across the whole city. Each 16 px patch has a precomputed DINOv3 embedding; search is cosine
similarity, and a small logistic regression learns from your "Like this" / "Not this" labels. No
neural network runs here. Best on a desktop browser.

Code and results: https://github.com/marco-willi/sat-finder

## Attribution

- **Imagery and evaluation labels:** Stadt Wien, Orthofoto and FMZK (data.wien.gv.at), CC BY 4.0.
- **Features:** DINOv3 (`vit_large_patch16_dinov3.sat493m`, Meta AI), used under the
  [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
