#!/usr/bin/env bash
# run_pipeline.sh — Master pipeline script for HEP-Agent MI300X
# Runs: setup → data → HPO → training → eval → HF upload → vLLM test
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
cd "${ROOT_DIR}"

STATE_FILE="${ROOT_DIR}/.pipeline_state.json"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# ── Defaults ──────────────────────────────────────────────────────────────────
BASE_MODEL="Qwen/Qwen3.5-9B"
HF_USERNAME=""
HF_TOKEN=""
WANDB_KEY=""
RUN_HPO="false"
BENCHMARKS="all"
SKIP_DATA="false"
SKIP_TRAINING="false"
SKIP_EVAL="false"
SKIP_UPLOAD="false"
SKIP_VLLM="false"
QLORA="false"

# ── Argument parsing ──────────────────────────────────────────────────────────
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --base-model MODEL      Base model (default: Qwen/Qwen3.5-9B)"
    echo "  --hf-username USERNAME  HuggingFace username (required for upload)"
    echo "  --hf-token TOKEN        HuggingFace API token"
    echo "  --wandb-key KEY         W&B API key"
    echo "  --run-hpo true|false    Run HPO sweep (default: false)"
    echo "  --benchmarks LIST       Comma-separated benchmarks or 'all'"
    echo "  --qlora                 Use QLoRA instead of full FT"
    echo "  --skip-data             Skip data preparation"
    echo "  --skip-training         Skip training"
    echo "  --skip-eval             Skip evaluation"
    echo "  --skip-upload           Skip HF Hub upload"
    echo "  --skip-vllm             Skip vLLM serving test"
    echo "  -h, --help              Show this help"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --base-model)     BASE_MODEL="$2"; shift 2 ;;
        --hf-username)    HF_USERNAME="$2"; shift 2 ;;
        --hf-token)       HF_TOKEN="$2"; shift 2 ;;
        --wandb-key)      WANDB_KEY="$2"; shift 2 ;;
        --run-hpo)        RUN_HPO="$2"; shift 2 ;;
        --benchmarks)     BENCHMARKS="$2"; shift 2 ;;
        --qlora)          QLORA="true"; shift ;;
        --skip-data)      SKIP_DATA="true"; shift ;;
        --skip-training)  SKIP_TRAINING="true"; shift ;;
        --skip-eval)      SKIP_EVAL="true"; shift ;;
        --skip-upload)    SKIP_UPLOAD="true"; shift ;;
        --skip-vllm)      SKIP_VLLM="true"; shift ;;
        -h|--help)        usage ;;
        *)                echo "Unknown arg: $1"; usage ;;
    esac
done

# Load .env if present
[[ -f "${ROOT_DIR}/.env" ]] && source "${ROOT_DIR}/.env"

# CLI args override env
[[ -n "${HF_TOKEN}" ]] && export HF_TOKEN
[[ -n "${WANDB_KEY}" ]] && export WANDB_KEY WANDB_API_KEY="${WANDB_KEY}"
[[ -n "${HF_USERNAME}" ]] && export HF_USERNAME

REPO_NAME="hep-agent-$(echo "${BASE_MODEL}" | tr '/' '-' | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9-]/-/g')-mi300x"
export HF_REPO_NAME="${REPO_NAME}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
PIPELINE_LOG="${LOG_DIR}/pipeline_${TIMESTAMP}.log"

# ── Helpers ───────────────────────────────────────────────────────────────────
log()  { echo "[$(date '+%H:%M:%S')] [PIPELINE] $*" | tee -a "${PIPELINE_LOG}"; }
die()  { log "FATAL: $*"; exit 1; }

stage_done() {
    local stage="$1"
    python3 -c "
import json, time, pathlib
p = pathlib.Path('${STATE_FILE}')
state = json.loads(p.read_text()) if p.exists() else {}
state['${stage}'] = 'done'
state['${stage}_time'] = time.strftime('%Y-%m-%dT%H:%M:%SZ')
p.write_text(json.dumps(state, indent=2))
"
}

stage_is_done() {
    local stage="$1"
    python3 -c "
import json, pathlib, sys
p = pathlib.Path('${STATE_FILE}')
if not p.exists(): sys.exit(1)
state = json.loads(p.read_text())
sys.exit(0 if state.get('${stage}') == 'done' else 1)
" 2>/dev/null
}

TOTAL_START=$(date +%s)

# ── Banner ────────────────────────────────────────────────────────────────────
log "╔══════════════════════════════════════════════════╗"
log "║         HEP-Agent MI300X Pipeline                ║"
log "╠══════════════════════════════════════════════════╣"
log "║ Model:     ${BASE_MODEL}"
log "║ HF User:   ${HF_USERNAME:-not set}"
log "║ HPO:       ${RUN_HPO}"
log "║ QLoRA:     ${QLORA}"
log "║ Timestamp: ${TIMESTAMP}"
log "╚══════════════════════════════════════════════════╝"

# ── Stage 1: Setup Verification ──────────────────────────────────────────────
log ""
log "══ Stage 1/7: Setup Verification ══"
T_START=$(date +%s)
bash "${SCRIPT_DIR}/verify_setup.sh" 2>&1 | tee -a "${PIPELINE_LOG}" \
    || die "Setup verification failed. Fix errors before continuing."
T_END=$(date +%s)
log "Setup verification complete ($(( T_END - T_START ))s)"
stage_done "setup"

# Start GPU monitor in background
log "Starting GPU monitor in background..."
python3 "${ROOT_DIR}/monitoring/gpu_monitor.py" \
    --log-dir "${ROOT_DIR}/monitoring/logs" \
    --interval 5 \
    >> "${LOG_DIR}/gpu_monitor_${TIMESTAMP}.log" 2>&1 &
GPU_MONITOR_PID=$!
log "GPU monitor PID: ${GPU_MONITOR_PID}"

cleanup() {
    log "Stopping GPU monitor (PID=${GPU_MONITOR_PID})..."
    kill "${GPU_MONITOR_PID}" 2>/dev/null || true
}
trap cleanup EXIT

# ── Stage 2: Data Preparation ─────────────────────────────────────────────────
log ""
log "══ Stage 2/7: Data Preparation ══"
if [[ "${SKIP_DATA}" == "true" ]] || stage_is_done "data"; then
    log "Skipping data preparation (already done or --skip-data)."
else
    T_START=$(date +%s)
    python3 "${ROOT_DIR}/data/prepare_data.py" \
        --base-model "${BASE_MODEL}" \
        --output-dir "${ROOT_DIR}/data/processed" \
        --cache-dir "${ROOT_DIR}/data/cache" \
        2>&1 | tee -a "${PIPELINE_LOG}" \
        || die "Data preparation failed."
    T_END=$(date +%s)
    log "Data preparation complete ($(( T_END - T_START ))s)"
    stage_done "data"
fi

# ── Stage 3: HPO Sweep (optional) ────────────────────────────────────────────
log ""
log "══ Stage 3/7: HPO Sweep ══"
SKIP_HPO_FLAG=""
if [[ "${RUN_HPO}" != "true" ]]; then
    log "HPO disabled (--run-hpo false). Using default hyperparameters."
    SKIP_HPO_FLAG="--skip-hpo"
fi

if stage_is_done "hpo"; then
    log "HPO already complete (state file)."
elif [[ -n "${SKIP_HPO_FLAG}" ]]; then
    python3 "${ROOT_DIR}/training/hpo_sweep.py" \
        --base-model "${BASE_MODEL}" \
        --skip-hpo \
        2>&1 | tee -a "${PIPELINE_LOG}"
    stage_done "hpo"
else
    T_START=$(date +%s)
    python3 "${ROOT_DIR}/training/hpo_sweep.py" \
        --base-model "${BASE_MODEL}" \
        2>&1 | tee -a "${PIPELINE_LOG}" \
        || die "HPO sweep failed."
    T_END=$(date +%s)
    log "HPO complete ($(( T_END - T_START ))s)"
    stage_done "hpo"
fi

# Apply best HPO params if available
HPO_BEST="${ROOT_DIR}/logs/hpo_best_params.yaml"
if [[ -f "${HPO_BEST}" ]]; then
    log "HPO best params found at ${HPO_BEST}"
fi

# ── Stage 4: Training ─────────────────────────────────────────────────────────
log ""
log "══ Stage 4/7: Fine-Tuning ══"
if [[ "${SKIP_TRAINING}" == "true" ]]; then
    log "Skipping training (--skip-training)."
elif stage_is_done "training"; then
    log "Training already complete (state file)."
else
    T_START=$(date +%s)
    TRAIN_SCRIPT="${ROOT_DIR}/training/train_full.py"
    [[ "${QLORA}" == "true" ]] && TRAIN_SCRIPT="${ROOT_DIR}/training/train_qlora.py"

    python3 "${TRAIN_SCRIPT}" \
        --base-model "${BASE_MODEL}" \
        --train-file "${ROOT_DIR}/data/processed/train.jsonl" \
        --val-file "${ROOT_DIR}/data/processed/val.jsonl" \
        --output-dir "${ROOT_DIR}/checkpoints" \
        --log-dir "${LOG_DIR}" \
        2>&1 | tee -a "${PIPELINE_LOG}" \
        || die "Training failed."
    T_END=$(date +%s)
    log "Training complete ($(( T_END - T_START ))s = $(( (T_END - T_START) / 3600 ))h)"
    stage_done "training"
fi

# Determine trained model path
FINETUNED_MODEL="${ROOT_DIR}/checkpoints/final"
if [[ "${QLORA}" == "true" ]]; then
    FINETUNED_MODEL="${ROOT_DIR}/checkpoints_qlora/merged_final"
fi

if [[ ! -d "${FINETUNED_MODEL}" ]]; then
    # Try to find best checkpoint
    BEST_CKPT=$(ls -d "${ROOT_DIR}/checkpoints/checkpoint-"* 2>/dev/null | tail -1 || echo "")
    [[ -n "${BEST_CKPT}" ]] && FINETUNED_MODEL="${BEST_CKPT}"
fi
log "Finetuned model: ${FINETUNED_MODEL}"

# ── Stage 5: Evaluation ───────────────────────────────────────────────────────
log ""
log "══ Stage 5/7: Evaluation ══"
if [[ "${SKIP_EVAL}" == "true" ]]; then
    log "Skipping evaluation (--skip-eval)."
elif stage_is_done "evaluation"; then
    log "Evaluation already complete (state file)."
else
    T_START=$(date +%s)
    python3 "${ROOT_DIR}/evaluation/run_all_benchmarks.py" \
        --finetuned-model "${FINETUNED_MODEL}" \
        --base-model "${BASE_MODEL}" \
        --config "${ROOT_DIR}/config/eval_config.yaml" \
        --benchmarks "${BENCHMARKS}" \
        2>&1 | tee -a "${PIPELINE_LOG}" \
        || { log "WARNING: Evaluation had errors (continuing)..."; }
    T_END=$(date +%s)
    log "Evaluation complete ($(( T_END - T_START ))s)"
    stage_done "evaluation"
fi

# Find latest eval results
EVAL_RESULTS_DIR=$(ls -d "${ROOT_DIR}/evaluation/results/"* 2>/dev/null | tail -1 || echo "")

# ── Stage 6: HF Hub Upload ────────────────────────────────────────────────────
log ""
log "══ Stage 6/7: HuggingFace Hub Upload ══"
if [[ "${SKIP_UPLOAD}" == "true" ]]; then
    log "Skipping HF upload (--skip-upload)."
elif stage_is_done "hf_upload"; then
    log "HF upload already complete (state file)."
elif [[ -z "${HF_TOKEN}" ]]; then
    log "WARNING: HF_TOKEN not set. Skipping upload."
elif [[ -z "${HF_USERNAME}" ]]; then
    log "WARNING: HF_USERNAME not set. Skipping upload."
else
    T_START=$(date +%s)
    python3 "${ROOT_DIR}/deployment/upload_to_hf.py" \
        --model-dir "${FINETUNED_MODEL}" \
        --hf-username "${HF_USERNAME}" \
        --repo-name "${REPO_NAME}" \
        --hf-token "${HF_TOKEN}" \
        --training-config "${ROOT_DIR}/config/training_config.yaml" \
        ${EVAL_RESULTS_DIR:+--eval-results-dir "${EVAL_RESULTS_DIR}"} \
        2>&1 | tee -a "${PIPELINE_LOG}" \
        || die "HF upload failed."
    T_END=$(date +%s)
    log "HF upload complete ($(( T_END - T_START ))s)"
    stage_done "hf_upload"
fi

# ── Stage 7: vLLM Serving Test ────────────────────────────────────────────────
log ""
log "══ Stage 7/7: vLLM Serving Test ══"
if [[ "${SKIP_VLLM}" == "true" ]]; then
    log "Skipping vLLM test (--skip-vllm)."
elif stage_is_done "vllm_test"; then
    log "vLLM test already complete (state file)."
else
    T_START=$(date +%s)
    HF_MODEL_ID="${HF_USERNAME:+${HF_USERNAME}/}${REPO_NAME}"
    VLLM_MODEL="${HF_MODEL_ID:-${FINETUNED_MODEL}}"

    python3 "${ROOT_DIR}/deployment/test_vllm_inference.py" \
        --model "${VLLM_MODEL}" \
        --output "${ROOT_DIR}/evaluation/results/vllm_benchmark.json" \
        2>&1 | tee -a "${PIPELINE_LOG}" \
        || log "WARNING: vLLM test failed (non-fatal). Check vLLM ROCm installation."
    T_END=$(date +%s)
    log "vLLM test complete ($(( T_END - T_START ))s)"
    stage_done "vllm_test"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
TOTAL_END=$(date +%s)
TOTAL_HOURS=$(echo "scale=2; (${TOTAL_END} - ${TOTAL_START}) / 3600" | bc)
log ""
log "╔══════════════════════════════════════════════════╗"
log "║             PIPELINE COMPLETE                    ║"
log "╠══════════════════════════════════════════════════╣"
log "║ Total time:    ${TOTAL_HOURS} hours"
log "║ Model:         ${FINETUNED_MODEL}"
[[ -n "${HF_USERNAME}" ]] && log "║ HF Hub:        https://huggingface.co/${HF_USERNAME}/${REPO_NAME}"
log "║ Log:           ${PIPELINE_LOG}"
log "╚══════════════════════════════════════════════════╝"
