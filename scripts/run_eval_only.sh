#!/usr/bin/env bash
# run_eval_only.sh — Run evaluation benchmarks only.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.."
cd "${ROOT_DIR}"
[[ -f .env ]] && source .env

FINETUNED_MODEL="${1:-./checkpoints/final}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"
BENCHMARKS="${BENCHMARKS:-all}"

echo "Evaluating: ${FINETUNED_MODEL}"
python3 evaluation/run_all_benchmarks.py \
    --finetuned-model "${FINETUNED_MODEL}" \
    --base-model "${BASE_MODEL}" \
    --config config/eval_config.yaml \
    --benchmarks "${BENCHMARKS}" \
    "$@"
echo "Evaluation complete."
