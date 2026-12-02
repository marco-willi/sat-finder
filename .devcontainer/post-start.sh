#!/bin/bash
# Post-start command: Runs every time the container starts

set -e

echo "Running post-start tasks..."

echo ""
echo "uv: $(uv --version)"
echo "Python: $(which python) ($(python --version))"
echo "Node: $(node --version 2>/dev/null || echo 'not found') | npm: $(npm --version 2>/dev/null || echo 'not found')"

echo ""
echo "Container ready!"
