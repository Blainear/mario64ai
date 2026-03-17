#!/bin/bash
# Run inside Ubuntu WSL. Ensure sm64 source is at ~/sm64 (or set SM64_DIR).
# Example: git clone https://github.com/sm64-port/sm64-port.git ~/sm64

set -e
echo "=== Install sm64 build dependencies ==="
sudo apt install -y build-essential git libsdl2-dev libglew-dev python3-dev libz-dev

SM64_DIR="${SM64_DIR:-$HOME/sm64}"
if [[ ! -d "$SM64_DIR" ]]; then
  echo "Source dir not found: $SM64_DIR"
  echo "Clone the repo first, e.g.: git clone https://github.com/sm64-port/sm64-port.git $SM64_DIR"
  exit 1
fi

echo ""
echo "=== Build sm64 (VERSION=us, -j8) ==="
cd "$SM64_DIR"
make VERSION=us -j8

echo ""
echo "=== Build done ==="
