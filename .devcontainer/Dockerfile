# Dev container image for satfinder
#
# Base: Debian bookworm + Python 3.14 (devcontainers image => non-root `vscode`
# user, zsh, git and common build tooling already present).
ARG VARIANT="3-3.14-bookworm"
FROM mcr.microsoft.com/devcontainers/python:${VARIANT}

# uv (fast Python package/project manager)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# UV_LINK_MODE=copy: the workspace is a bind mount on a different filesystem than the
# uv cache, so hardlinking is not possible (avoids a warning on every `uv sync`).
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    SHELL=/usr/bin/zsh

# System dependencies. CUDA is NOT installed here: the cu128 torch wheels (installed by uv
# into .venv, see pyproject.toml's `gpu` dependency group) bundle their own CUDA runtime +
# cuDNN, and the GPU driver is injected at runtime by the NVIDIA Container Toolkit via
# `--gpus=all` (see devcontainer.json's hostRequirements.gpu).
#   - ffmpeg / libgl1 / libglib2.0-0: OpenCV + video decoding
#   - make, graphviz: Makefile targets and diagrams
#   - git-lfs: sample imagery, DeepZoom tiles and embeddings are LFS-tracked
#   - openssh-client: ssh into Lambda GPU boxes (scripts/lambda)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    git-lfs \
    graphviz \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    make \
    openssh-client \
    pkg-config \
    rsync \
    unzip \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# 7860 Gradio | 8888 JupyterLab | 6006 TensorBoard
EXPOSE 7860 8888 6006

CMD ["/usr/bin/zsh"]
