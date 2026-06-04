#!/usr/bin/env bash
# run_data_only.sh — Run data preparation pipeline only.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.."
cd "${ROOT_DIR}"
[[ -f .env ]] && source .env
BASE_MODEL="${1:-Qwen/Qwen3.5-9B}"
echo "Preparing data for model: ${BASE_MODEL}"
python3 data/prepare_data.py \
    --base-model "${BASE_MODEL}" \
    --output-dir data/processed \
    --cache-dir data/cache
echo "Data preparation complete."
