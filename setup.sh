#!/usr/bin/env bash
# setup.sh — Environment setup for hep-agent-mi300x on AMD MI300X (ROCm 7.0)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${SCRIPT_DIR}/logs/setup_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${SCRIPT_DIR}/logs"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_FILE"; }
die() { log "ERROR: $*"; exit 1; }

log "=== HEP-Agent MI300X Setup ==="
log "Working directory: ${SCRIPT_DIR}"

# ── Python version check ──────────────────────────────────────────────────────
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
log "Python: ${PYTHON_VERSION}"
python3 -c "import sys; assert sys.version_info >= (3, 10), 'Python 3.10+ required'" \
    || die "Python 3.10+ required, got ${PYTHON_VERSION}"

# ── ROCm check ────────────────────────────────────────────────────────────────
if command -v rocm-smi &>/dev/null; then
    log "ROCm detected: $(rocm-smi --version 2>/dev/null | head -1 || echo 'version unknown')"
    ROCM_AVAILABLE=1
else
    log "WARNING: rocm-smi not found. Assuming CUDA environment or pre-installed ROCm."
    ROCM_AVAILABLE=0
fi

# ── Install pip dependencies ──────────────────────────────────────────────────
log "Upgrading pip..."
python3 -m pip install --upgrade pip setuptools wheel 2>&1 | tail -3

log "Installing core dependencies..."

# PyTorch is pre-installed in Docker image; skip if correct version present
TORCH_VERSION=$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null || echo "")
if [[ "$TORCH_VERSION" == *"2.6"* ]]; then
    log "PyTorch ${TORCH_VERSION} already installed — skipping torch install."
else
    log "Installing PyTorch 2.6.0 for ROCm 7.0..."
    pip install torch==2.6.0 --extra-index-url https://download.pytorch.org/whl/rocm7.0 \
        2>&1 | tail -5
fi

# Install most deps from requirements.txt, excluding torch (already handled) and ROCm-special packages
log "Installing requirements (excluding torch, flash-attn, vllm, unsloth)..."
grep -v -E "^(torch|flash-attn|vllm|unsloth)" "${SCRIPT_DIR}/requirements.txt" | \
    grep -v "^#" | grep -v "^$" | \
    pip install -r /dev/stdin 2>&1 | tail -10

# ── bitsandbytes ROCm ─────────────────────────────────────────────────────────
log "Installing bitsandbytes ROCm build..."
pip install bitsandbytes==0.45.0 \
    --extra-index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0/ \
    2>&1 | tail -5 || {
    log "ROCm bitsandbytes failed; falling back to standard build (CPU fallback for optimizer)"
    pip install bitsandbytes==0.45.0 2>&1 | tail -3
}

# ── Flash Attention 2 for ROCm ────────────────────────────────────────────────
log "Installing Flash Attention 2 (ROCm)..."
pip install flash-attn==2.7.3 \
    --extra-index-url https://download.pytorch.org/whl/rocm7.0 \
    2>&1 | tail -5 || {
    log "WARNING: flash-attn ROCm install failed. Will use eager attention as fallback."
    log "Set FLASH_ATTN_AVAILABLE=0 in .env to suppress this warning."
}

# ── Unsloth ───────────────────────────────────────────────────────────────────
log "Installing Unsloth..."
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" \
    2>&1 | tail -5 || {
    log "WARNING: Unsloth install failed. Will use HF Transformers + Accelerate fallback."
    log "Training will proceed without Unsloth (slower but functional)."
}

# ── vLLM ROCm ────────────────────────────────────────────────────────────────
log "Installing vLLM (ROCm 7.0)..."
pip install vllm \
    --extra-index-url https://download.pytorch.org/whl/rocm7.0 \
    2>&1 | tail -5 || {
    log "WARNING: vLLM ROCm install failed. Trying standard vLLM..."
    pip install vllm==0.6.4.post1 2>&1 | tail -3 || \
        log "WARNING: vLLM not available. Serving step will be skipped."
}

# ── NLTK data ─────────────────────────────────────────────────────────────────
log "Downloading NLTK data..."
python3 -c "
import nltk
for pkg in ['punkt', 'stopwords', 'averaged_perceptron_tagger']:
    try:
        nltk.download(pkg, quiet=True)
    except Exception as e:
        print(f'NLTK {pkg}: {e}')
"

# ── Create directory structure ────────────────────────────────────────────────
log "Creating project directories..."
for d in \
    data/processed data/raw data/cache \
    checkpoints/best checkpoints/latest \
    evaluation/results \
    monitoring/logs \
    logs; do
    mkdir -p "${SCRIPT_DIR}/${d}"
done

# ── .env setup ────────────────────────────────────────────────────────────────
if [[ ! -f "${SCRIPT_DIR}/.env" ]]; then
    cp "${SCRIPT_DIR}/.env.example" "${SCRIPT_DIR}/.env"
    log "Created .env from .env.example — please fill in your tokens."
else
    log ".env already exists — not overwriting."
fi

# ── ROCm environment variables ────────────────────────────────────────────────
if [[ "$ROCM_AVAILABLE" -eq 1 ]]; then
    cat >> "${SCRIPT_DIR}/.env" << 'EOF'

# ROCm performance tuning (appended by setup.sh)
HSA_OVERRIDE_GFX_VERSION=11.0.0
ROCM_PATH=/opt/rocm
HIP_VISIBLE_DEVICES=0
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
EOF
    log "ROCm environment variables appended to .env"
fi

# ── Verify installation ───────────────────────────────────────────────────────
log "Verifying installation..."
python3 - << 'EOF'
import sys

checks = {
    "torch": lambda: __import__("torch").__version__,
    "transformers": lambda: __import__("transformers").__version__,
    "datasets": lambda: __import__("datasets").__version__,
    "accelerate": lambda: __import__("accelerate").__version__,
    "trl": lambda: __import__("trl").__version__,
    "wandb": lambda: __import__("wandb").__version__,
    "optuna": lambda: __import__("optuna").__version__,
    "datasketch": lambda: __import__("datasketch").__version__,
}
failed = []
for pkg, ver_fn in checks.items():
    try:
        v = ver_fn()
        print(f"  ✓ {pkg}=={v}")
    except Exception as e:
        print(f"  ✗ {pkg}: {e}")
        failed.append(pkg)
if failed:
    print(f"\nMissing: {failed}")
    sys.exit(1)
else:
    print("\nCore dependencies: OK")
EOF

log "=== Setup complete ==="
log "Next: run 'bash scripts/verify_setup.sh' to validate GPU + ROCm"
