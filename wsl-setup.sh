#!/bin/bash
# Run this inside Ubuntu WSL: wsl -d Ubuntu-22.04, then: bash wsl-setup.sh
# Or from PowerShell: wsl -d Ubuntu-22.04 bash -c "cd /mnt/f/mario64ai && bash wsl-setup.sh"

set -e
echo "=== Step 1: apt update and install system packages ==="
sudo apt update && sudo apt install -y build-essential git python3-pip xvfb libsdl2-dev libglew-dev

echo ""
echo "=== Step 2: pip install Python packages ==="
pip install sample-factory stable-baselines3 gymnasium numpy tensorboard

echo ""
echo "=== Step 3: pip install PyTorch (CUDA 12.1) ==="
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo ""
echo "=== Done ==="
