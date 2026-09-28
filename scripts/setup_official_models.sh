#!/usr/bin/env bash
set -euo pipefail

mkdir -p deps
if [ -e deps/vjepa2 ]; then
  echo "deps/vjepa2 already exists; leaving it untouched"
else
  git clone https://github.com/facebookresearch/vjepa2.git deps/vjepa2
fi
echo "Record the checked-out official source commit:"
git -C deps/vjepa2 rev-parse HEAD
