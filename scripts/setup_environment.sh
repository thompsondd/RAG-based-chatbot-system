#!/bin/bash
set -e

echo "========================================="
echo "Vietnamese Legal RAG - Environment Setup"
echo "========================================="

# Check Python version
echo "[1/3] Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "       Python version: $python_version"

required_version="3.10"
if ! python3 -c "import sys; exit(0 if sys.version_info >= (3,10) else 1)"; then
    echo "ERROR: Python 3.10+ required. Current: $python_version"
    exit 1
fi

# Install UV if not present
echo "[2/3] Checking UV package manager..."
if ! command -v uv &> /dev/null; then
    echo "       UV not found. Installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
    echo "       UV installed successfully!"
else
    echo "       UV already installed: $(uv --version)"
fi

# Install dependencies
echo "[3/3] Installing dependencies with UV..."
uv sync

echo ""
echo "========================================="
echo "Setup complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "  1. Activate environment: source .venv/bin/activate"
echo "  2. Configure paths in config.py"
echo "  3. Run data processing or evaluations"
echo ""
