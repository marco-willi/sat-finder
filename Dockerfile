# Demo image for the Hugging Face "CPU Basic" Space (2 vCPU, 16 GB RAM, port 7860).
# Online code only: numpy/pillow/fastapi, NO torch/timm/opencv (extraction is offline).
# The feature store is not in the image: app.py downloads it from the HF Dataset revision pinned in
# configs/deploy.yaml (docs/designs/publish_demo.md §3).
#   make docker            (build + run with --cpus=2 --memory=16g)
#   local store, no download:
#   docker run --rm --cpus=2 --memory=16g -p 7860:7860 -v "$PWD/data/features:/data/features:ro" \
#       -e SATFINDER_NO_DOWNLOAD=1 satfinder-app
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# HF Spaces run the container as uid 1000
RUN useradd -m -u 1000 user && mkdir -p /data /app && chown user /data /app
USER user

WORKDIR /app
COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-default-groups --group app --no-install-project

COPY --chown=user src/ src/
COPY --chown=user configs/deploy.yaml configs/
COPY --chown=user configs/presets/ configs/presets/
COPY --chown=user configs/regions/ configs/regions/
COPY --chown=user static/ static/
COPY --chown=user app.py ./
# option 2 (deploy.yaml default_store): the small default store served from the first second
# (`make default-store`; the directory holds only a README otherwise)
COPY --chown=user data/default/ default/
RUN uv sync --frozen --no-dev --no-default-groups --group app

# /data is writable and ephemeral (free Space disk does not survive restarts); HF_HOME keeps the hub
# cache out of /data/features
ENV PATH="/app/.venv/bin:$PATH" SATFINDER_DATA_DIR=/data HF_HOME=/data/.hf PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
