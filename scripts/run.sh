#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/run.sh <validate|assets|cache|train|train-l1|infer> <config> [options]" >&2
  exit 2
fi

stage="$1"
config="$2"
shift 2

case "$stage" in
  validate) python -m see_jepa.validate_setup --config "$config" "$@" ;;
  assets) python -m see_jepa.download_assets --config "$config" "$@" ;;
  cache) python -m see_jepa.prepare_latents --config "$config" "$@" ;;
  train) python -m see_jepa.train_image_adapter --config "$config" "$@" ;;
  train-l1) python -m see_jepa.train_adapter --config "$config" "$@" ;;
  infer) python -m see_jepa.infer --config "$config" "$@" ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
