#!/usr/bin/env bash
# run_training_only.sh — Run training only (assumes data is prepared).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.."
cd "${ROOT_DIR}"
[[ -f .env ]] && source .env

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"
QLORA="${QLORA:-false}"
SCRIPT="training/train_full.py"
[[ "${QLORA}" == "true" ]] && SCRIPT="training/train_qlora.py"

echo "Starting training: model=${BASE_MODEL}  qlora=${QLORA}"
python3 "${SCRIPT}" \
    --base-model "${BASE_MODEL}" \
    --train-file data/processed/train.jsonl \
    --val-file data/processed/val.jsonl \
    --output-dir checkpoints \
    --log-dir logs \
    "$@"
echo "Training complete."
