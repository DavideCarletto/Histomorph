#!/bin/bash

# Stop execution on any error
set -e

# Change directory to the project root
cd "$(dirname "$0")/../.."

echo "========================================="
echo "Creating virtual environment..."
echo "========================================="

# Check if .venv already exists
if [ -d ".venv" ]; then
    echo "Virtual environment already exists. Skipping creation."
else
    python3 -m venv .venv
fi

echo "Activating env..."
source .venv/bin/activate

echo "pip upgrade..."
pip install --upgrade pip

echo "========================================="
echo "Installing dependencies..."
echo "========================================="

# Install PyTorch with CUDA 12.8 support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "Installing HistoMorph and WSI dependencies from pyproject.toml..."
pip install -e ".[wsi]"

echo "========================================="
echo "Installation successfully finished!"
echo "========================================="
echo "Remember activating venv before working:"
echo "$ source .venv/bin/activate"
