# Satellite Structure Finder 🛰️

[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/marco-willi/sat-finder)

**🚀 [Try the live demo on Hugging Face Spaces](https://huggingface.co/spaces/marco-willi/sat-finder)**
(desktop browser; it may take a minute to wake up)

Click a spot on an aerial image of **all of Vienna** and find every place that looks like it. A
satellite-adapted **DINOv3** vision transformer turns the city into 10.4 million patch embeddings
once, offline. The app then searches all of them on two CPU cores in about a second, and learns a
small classifier from your Like / Not clicks.

![Application interface](docs/img/ui_screenshot.jpg)

## Features

- 🎯 **Point-and-click search**: click what you want (Like) and what you don't (Not), directly on the map
- 🗺️ **The whole city**: 415 km² of Vienna at 0.4 m per pixel, not just a single cut-out
- 🧠 **Trained finder**: after 2 Like + 2 Not clicks, a logistic classifier replaces plain similarity
- ⚡ **Fast on a CPU**: compressed embeddings (2.8 GB instead of 21 GB) and an exact pruned scan, about 1 s per search
- 📊 **Heat map and results gallery**: see where matches are, then label the top results in batches
- 🎨 **Patch grid overlay**: shows the 16×16 pixel patches the model sees
- ✨ **Try-it presets**: sports fields and solar panels, one click to a working example
- 💾 **Your classes stay with you**: saved in the browser, exportable as JSON

## Demo

### Finding garden pools

<table>
<tr>
<td width="25%"><img src="docs/img/ui_pools_grid.jpg" alt="Patch grid over a garden-plot area" /></td>
<td width="25%"><img src="docs/img/ui_pool_click.jpg" alt="Pools clicked as Like, surroundings as Not" /></td>
<td width="25%"><img src="docs/img/ui_pool_find1.jpg" alt="Heat map: pools light up red" /></td>
<td width="25%"><img src="docs/img/ui_pool_find2.jpg" alt="Another garden-plot area with pools" /></td>
</tr>
<tr>
<td align="center"><b>1. Zoom in</b><br/>The grid shows the 16×16 px patches</td>
<td align="center"><b>2. Select examples</b><br/>Green = Like, red = Not</td>
<td align="center"><b>3. Find similar</b><br/>The heat map highlights matches</td>
<td align="center"><b>4. Look around</b><br/>Another area of the city</td>
</tr>
</table>

### Finding cars

<table>
<tr>
<td width="50%"><img src="docs/img/ui_select_cars.jpg" alt="Cars clicked as Like, road as Not" /></td>
<td width="50%"><img src="docs/img/ui_find_cars.jpg" alt="Heat map: parked cars along the streets" /></td>
</tr>
<tr>
<td align="center"><b>1. Select examples</b><br/>A few parked cars as Like, the road next to them as Not</td>
<td align="center"><b>2. Find similar</b><br/>Parked cars light up along the streets</td>
</tr>
</table>



## How It Works

### Architecture

```mermaid
flowchart TB
    WMTS[("Vienna Orthofoto 2024<br/>WMTS, zoom 18")]

    subgraph offline["Offline · GPU, once"]
        M["DINOv3-SAT ViT-L/16<br/>frozen, 512 px windows"]
        E["1024-d per 16×16 px patch"]
        C["PCA 256 + int8"]
        M --> E --> C
    end

    HF[("HF Dataset<br/>2.8 GB store")]

    subgraph online["Online · HF Space, 2 vCPU, no GPU"]
        S["Store in memory<br/>10.4 M patches"]
        SC["Score<br/>quick match / trained finder"]
        G["Merge into objects<br/>top 100 + heat tiles"]
        S --> SC --> G
    end

    V["Browser<br/>OpenSeadragon viewer"]

    WMTS --> M
    C --> HF --> S
    V -- "Like / Not" --> SC
    G -- "results" --> V
    WMTS -. "basemap" .-> V
```

### Algorithm

1. **Pre-computation**: the city is cut into 512 px windows; DINOv3 produces one 1024-dimensional
   embedding for every 16×16 pixel patch. PCA to 256 dimensions plus int8 quantisation shrinks the
   store 8× so it fits a free CPU host.
2. **User interaction**: you click structures you want (Like) and structures to avoid (Not), or draw
   a box with Alt-drag.
3. **Scoring**, one of two methods:
   - **Quick match** (from one click): cosine similarity to the mean Like embedding, minus 0.5 × the
     mean Not embedding (as in v1).
   - **Trained finder** (from 2 Like + 2 Not): logistic regression on your examples plus 4,000
     random background patches. It is far more precise: on water, average precision 0.81 instead
     of 0.21 with 20 examples.
4. **Search**: all 10.4 million patches are scored. The quick match skips most of them after the
   first 64 dimensions, using a bound that never changes the result.
5. **Results**: neighbouring high-scoring patches are merged into objects, duplicates removed, and
   the best 100 shown as a heat map and a gallery you can label in batches.

### DINOv3: self-supervised vision transformer

The features come from [**DINOv3**](https://arxiv.org/abs/2508.10104) (Siméoni et al., 2025) by Meta
AI, in its satellite-adapted variant
[`vit_large_patch16_dinov3.sat493m`](https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m),
pre-trained on 493 million satellite images. The model stays frozen; nothing is fine-tuned.

- Architecture: Vision Transformer, ViT-L/16 (~300 M parameters)
- Patch size: 16×16 pixels (6.4 m at zoom 18)
- Embedding dimension: 1024 (256 after PCA)

## Results

Measured on Vienna's 2024 imagery, with land-cover polygons from the city's open data (FMZK) as
ground truth. Details in [docs/compression_benchmark.md](docs/compression_benchmark.md) and
[docs/space.md](docs/space.md).

| | |
| --- | --- |
| **Trained finder vs quick match** (water, 20 examples) | average precision 0.81 vs 0.21 |
| **Compression** (PCA 256 + int8) | 21.3 GB → 2.79 GB, accuracy −2 % to −6 % |
| **Sports-field preset** | 12 of its first 12 results are real sports fields |
| **Search time** on the free Space (p95) | quick match 1.25 s, trained finder 1.6 s |
| **Cold start** of the sleeping Space | first search after 10–18 s, all of Vienna after 46–98 s |

What did not help: removing positional bias from the features, 4-bit quantisation (smaller but
2–4× slower in numpy), and re-ranking with the uncompressed embeddings.

## Data Source

### Vienna Orthofoto 2024
- **Source**: Stadt Wien Open Government Data
- **License**: CC BY 4.0
- **Attribution**: "Datenquelle: Stadt Wien – data.wien.gv.at"
- **Layer**: WMTS `lb2024`, zoom 18 (~0.4 m per pixel)
- **Coverage**: everything inside the city boundary, 30 × 24 km
- **WMTS URL**: https://mapsneu.wien.gv.at/wmtsneu/1.0.0/WMTSCapabilities.xml

The city boundary and the FMZK land-cover polygons used for evaluation are also Stadt Wien open
data (CC BY 4.0).

## Quick Start

### Installation

```bash
git clone https://github.com/marco-willi/sat-finder.git
cd sat-finder
uv sync
```

The easiest setup is the VS Code devcontainer (**Dev Containers: Reopen in Container**); it also
installs OpenSeadragon and the pre-commit hooks.

### Run the app

```bash
make docker                       # the Space image; downloads the 2.8 GB store, http://localhost:7860
make serve SERVE_ARGS=--preload   # without Docker, needs the store in data/features/
```

Then open http://localhost:7860.

### Usage

1. Click **Try it: find sports fields** for a ready-made example, or start your own class
2. **Click on structures** in the map to mark examples
   - Green = Like (what you want to find)
   - Red = Not (what to avoid): use the Like / Not toggle or Shift+click
   - Alt-drag draws a box instead of a point
3. Click **Find similar**: the heat map and the results gallery update
4. **Label results** in the gallery: select cards, then Like this / Not this / Unsure
5. After 2 Like + 2 Not the **trained finder** takes over; every new label refines it
6. **Export** your class as JSON, or **Import** one later

Search method, result selection (top, uncertain, diverse) and a side-by-side comparison are under
**Advanced**.

## Development

### Project structure

```
sat-finder/
├── app.py                 # Space entry point (FastAPI)
├── src/satfinder/
│   ├── imagery/           # WMTS tiles, regions, windows
│   ├── features/          # DINOv3 extraction, compressed feature stores
│   ├── retrieval/         # quick match, trained finder, fast scan
│   ├── proposals/         # merging patches into objects, NMS
│   ├── annotations/       # labels and classes
│   └── app/               # API and search sessions
├── static/v2/             # OpenSeadragon viewer
├── configs/               # regions, codecs, deploy settings, presets
├── scripts/               # build, benchmarks, Space tooling
├── tests/
└── docs/                  # measurements and designs
```

### Key commands

```bash
make help            # all commands
make data-vienna     # download all Vienna tiles (~0.7 GB)
make build-vienna    # DINOv3 extraction on the GPU, then the compressed store
make eval-data       # FMZK evaluation sets
make serve           # run the app locally
make tests           # unit and API tests (no GPU)
make e2e             # browser test against a running app
```

## Limitations

- **Desktop only**: labelling needs a mouse and a wide screen.
- **Spring imagery**: the 2024 flight is from early spring, so most swimming pools are empty or
  covered. A summer layer is planned.
- **Fixed patch size**: 16×16 pixels (6.4 m) is too coarse for very small objects.
- **One city**: new imagery needs a GPU run to compute its embeddings.
- **Trained-finder search** takes 1.6 s on the free Space, slightly above the 1.5 s target.

## Citation

If you use this project, please cite DINOv3:

```bibtex
@misc{simeoni_dinov3_2025,
	title = {{DINOv3}},
	url = {http://arxiv.org/abs/2508.10104},
	doi = {10.48550/arXiv.2508.10104},
	publisher = {arXiv},
	author = {Siméoni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Michaël and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timothée and Moutakanni, Théo and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and Jégou, Hervé and Labatut, Patrick and Bojanowski, Piotr},
	month = aug,
	year = {2025},
}
```

## License

MIT License, see [LICENSE](LICENSE).

The imagery is licensed CC BY 4.0 by Stadt Wien. The DINOv3 weights are used under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).

## Acknowledgments

- **DINOv3**: Meta AI Research (Siméoni et al., 2025)
- **Satellite DINOv3 in timm**: Ross Wightman
- **Vienna Orthofoto**: Stadt Wien Open Government Data
- **OpenSeadragon**: deep zoom viewer (BSD-3-Clause)

This is the second version. The first one searched a single stitched image of central Vienna and
Graz with a Gradio interface.
