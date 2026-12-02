#!/bin/bash
# Post-create command: Runs once after container is created

set -e

echo "Running post-create setup..."

# Install Claude Code CLI
curl -fsSL https://claude.ai/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"

# Install pi coding agent
curl -fsSL https://pi.dev/install.sh | sh

# Ensure we're in the workspace
cd /workspace

# Git LFS hooks (sample imagery, DeepZoom tiles and embeddings are LFS-tracked)
git lfs install

# OpenSeadragon (deep-zoom viewer used by the Gradio app); gitignored, fetched here
OSD_VERSION="4.1.0"
if [ ! -f "static/js/openseadragon.min.js" ]; then
    echo "Downloading OpenSeadragon ${OSD_VERSION}..."
    mkdir -p static/js
    curl -fsSL -o static/js/openseadragon.min.js \
        "https://unpkg.com/openseadragon@${OSD_VERSION}/build/openseadragon/openseadragon.min.js"
fi

# Creates .venv/ in-project and installs the default dependency groups (see
# [tool.uv] default-groups in pyproject.toml). Also writes uv.lock on first run.
uv sync

# Auto-activate the in-project venv in every new terminal session
VENV_ACTIVATE="/workspace/.venv/bin/activate"

for RC in "$HOME/.bashrc" "$HOME/.zshrc"; do
    if [ -f "$RC" ]; then
        if ! grep -q "source $VENV_ACTIVATE" "$RC"; then
            {
                echo ""
                echo "# Auto-activate uv venv"
                echo "[ -f $VENV_ACTIVATE ] && source $VENV_ACTIVATE"
            } >> "$RC"
        fi
    fi
done

# Install pre-commit hooks if .pre-commit-config.yaml exists
if [ -f ".pre-commit-config.yaml" ]; then
    echo ""
    echo "Installing pre-commit hooks..."
    uv run pre-commit install || echo "Warning: Failed to install pre-commit hooks (continuing anyway)"
fi

echo ""
echo "Post-create setup complete!"
echo "Venv : /workspace/.venv"
echo "Python: $(/workspace/.venv/bin/python --version)"
