"""Create a DeepZoom pyramid (OpenSeadragon viewer tiles) from an image with pyvips.

uv run python scripts/make_dzi.py data/v1_assets/vienna.jpg data/v1_static/tiles_vienna/scene
"""

import sys
from pathlib import Path

import pyvips

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
pyvips.Image.new_from_file(str(src)).dzsave(str(out), tile_size=256, overlap=0, suffix=".jpg[Q=90]")
print("wrote", out.with_suffix(".dzi"))
