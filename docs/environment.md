# Environment notes

## Virtual environment
One uv-managed Linux venv in the repo: `/workspace/.venv` (create/update with `uv sync`). It must be
created *inside* the devcontainer: `/workspace` is a bind mount of the Windows host folder, and a
venv created on the Windows side (`Lib/`, `Scripts/`) is unusable in the container. If
`/workspace/.venv/Scripts` exists, delete `.venv` and `uv sync` again. `uv.lock` is platform-universal
(it has `win32`/`darwin` resolution markers by design) and is generated with `uv lock`.

`default-groups = ["dev", "offline", "gpu"]`: torch comes from the cu128 wheels, which also run on
CPU-only machines. The groups `cpu` and `gpu` are mutually exclusive; for CPU wheels use
`uv sync --no-default-groups --group dev --group offline --group cpu`. The demo image never
installs torch (see below). The host exports a Windows `VIRTUAL_ENV`, which uv only warns about;
`unset VIRTUAL_ENV` is in the shell rc files.

Versions (2026-11): Python 3.14.10, timm 1.0.30, pyvips 3.2 (libvips 8.18), gradio 6.31, numpy 2.5.
All key dependencies import on Python 3.14; CUDA 12.8 works on the RTX 4060 Laptop (8 GB).

## Data location
`SATFINDER_DATA_DIR` (default `<repo>/data`, gitignored, **persistent** because it is the host bind
mount). Measured with `scripts/bench_io.py` (2 GB float16 file, page cache evicted):

| Location | write | sequential read | random 2 KB row reads |
|---|---|---|---|
| `/workspace/data` (bind mount) | 65 MB/s | 82 MB/s | 28.8 k/s |
| `/home/vscode` (container overlay) | 112 MB/s | 262 MB/s | 69.6 k/s |

Decision: keep `/workspace/data` (persistent). It is ~3× slower than local disk when cold, which is
acceptable for offline builds (21 GB raw all-Vienna ≈ 4–5 min to read) and compressed stores
(≈ 2.6 GB). Hot working copies can be placed on the overlay disk for experiments. The container has
only ~11 GB RAM, so a 21 GB raw store must be memory-mapped.

## Dependency layout (lean online runtime vs offline stack)
`[project].dependencies` is the **online runtime** only (numpy, Pillow, fastapi, uvicorn, pydantic,
pyyaml, requests ≈ 93 MB venv). Everything heavy lives in the `offline` dependency group (torch
comes from `cpu`/`gpu`, plus timm, opencv, pyvips, scikit-learn, gradio, jupyter, …), which is
part of `default-groups`. The demo image therefore installs with
`uv sync --frozen --no-dev --no-default-groups` and never contains torch (enforced by
`tests/test_online_imports.py`).

## Browser tests
Chromium for end-to-end viewer checks: `uvx --from playwright playwright install chromium` plus
system libraries (`sudo apt-get install libatk1.0-0 libatk-bridge2.0-0 libcups2 libxkbcommon0
libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libpango-1.0-0 libcairo2 libasound2
libnss3 libnspr4 libatspi2.0-0`). Not part of the pytest suite yet.
