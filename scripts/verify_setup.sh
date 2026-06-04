#!/usr/bin/env bash
# verify_setup.sh — Verify ROCm, GPU, dependencies, and HF auth before training.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "${SCRIPT_DIR}")"
EXIT_CODE=0

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

pass() { echo -e "  ${GREEN}✓${NC} $*"; }
fail() { echo -e "  ${RED}✗${NC} $*"; EXIT_CODE=1; }
warn() { echo -e "  ${YELLOW}⚠${NC} $*"; }

echo "=== HEP-Agent MI300X Setup Verification ==="
echo ""

# ── Python ────────────────────────────────────────────────────────────────────
echo "[ Python ]"
PY_VER=$(python3 --version 2>&1 | awk '{print $2}')
if python3 -c "import sys; assert sys.version_info >= (3,10)" 2>/dev/null; then
    pass "Python ${PY_VER}"
else
    fail "Python 3.10+ required, got ${PY_VER}"
fi

# ── ROCm ──────────────────────────────────────────────────────────────────────
echo ""
echo "[ ROCm ]"
if command -v rocm-smi &>/dev/null; then
    ROCM_VER=$(rocm-smi --version 2>/dev/null | head -1 || echo "unknown")
    pass "rocm-smi found: ${ROCM_VER}"
    GPU_INFO=$(rocm-smi --showid 2>/dev/null | grep -E "GPU|Device" | head -3 || echo "N/A")
    pass "GPU detected: ${GPU_INFO}"
    MEM_INFO=$(rocm-smi --showmemuse 2>/dev/null | grep -i "memory\|vram" | head -2 || echo "N/A")
    echo "    Memory: ${MEM_INFO}"
else
    warn "rocm-smi not found. Will rely on PyTorch CUDA API."
fi

# ── PyTorch + GPU ─────────────────────────────────────────────────────────────
echo ""
echo "[ PyTorch + GPU ]"
python3 - << 'EOF'
import sys
try:
    import torch
    ver = torch.__version__
    print(f"  ✓ PyTorch: {ver}")
    if "rocm" in ver.lower() or "hip" in ver.lower():
        print("  ✓ ROCm build detected")
    elif torch.cuda.is_available():
        print("  ✓ CUDA available (non-ROCm build)")
    else:
        print("  ✗ No GPU available!")
        sys.exit(1)

    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        print(f"  ✓ GPU count: {n_gpus}")
        for i in range(n_gpus):
            props = torch.cuda.get_device_properties(i)
            mem_gb = props.total_memory / 1e9
            print(f"    GPU {i}: {props.name} ({mem_gb:.1f} GB)")
            if mem_gb < 80:
                print(f"    ⚠ GPU {i} has only {mem_gb:.1f} GB — full FT may need QLoRA")

        # Test bfloat16
        try:
            x = torch.randn(4, 4, dtype=torch.bfloat16, device="cuda")
            y = x @ x.T
            print("  ✓ bfloat16 matmul on CUDA: OK")
        except Exception as e:
            print(f"  ✗ bfloat16 test failed: {e}")
            sys.exit(1)
except ImportError as e:
    print(f"  ✗ PyTorch import failed: {e}")
    sys.exit(1)
EOF
[ $? -ne 0 ] && EXIT_CODE=1

# ── Core ML Dependencies ──────────────────────────────────────────────────────
echo ""
echo "[ Core ML Dependencies ]"
python3 - << 'EOF'
import sys
deps = {
    "transformers": "4.47",
    "accelerate": "1.1",
    "datasets": "3.1",
    "peft": "0.14",
    "trl": "0.12",
}
failed = []
for pkg, min_ver in deps.items():
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "unknown")
        print(f"  ✓ {pkg}=={ver}")
    except ImportError:
        print(f"  ✗ {pkg} not installed")
        failed.append(pkg)
if failed:
    sys.exit(1)
EOF
[ $? -ne 0 ] && EXIT_CODE=1

# ── Optional: Unsloth ─────────────────────────────────────────────────────────
echo ""
echo "[ Unsloth (optional) ]"
python3 -c "from unsloth import FastLanguageModel; print('  ✓ Unsloth available')" 2>/dev/null \
    || warn "Unsloth not available. Will use HF Transformers fallback (slower)."

# ── Optional: Flash Attention ─────────────────────────────────────────────────
echo ""
echo "[ Flash Attention 2 (optional) ]"
python3 -c "import flash_attn; print(f'  ✓ flash-attn=={flash_attn.__version__}')" 2>/dev/null \
    || warn "flash-attn not installed. Will use eager attention."

# ── bitsandbytes ─────────────────────────────────────────────────────────────
echo ""
echo "[ bitsandbytes ]"
python3 - << 'EOF'
try:
    import bitsandbytes as bnb
    print(f"  ✓ bitsandbytes=={bnb.__version__}")
    # Test 8-bit Adam
    import torch
    if torch.cuda.is_available():
        p = torch.randn(16, 16, device="cuda", requires_grad=True)
        opt = bnb.optim.Adam8bit([p], lr=1e-4)
        (p * p).sum().backward()
        opt.step()
        print("  ✓ 8-bit Adam test: OK")
except Exception as e:
    print(f"  ⚠ bitsandbytes issue: {e}")
    print("    Will fall back to adamw_torch_fused")
EOF

# ── HuggingFace Auth ──────────────────────────────────────────────────────────
echo ""
echo "[ HuggingFace Auth ]"
if [[ -f "${ROOT_DIR}/.env" ]]; then
    source "${ROOT_DIR}/.env"
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
    python3 - << 'EOF'
import os
from huggingface_hub import HfApi
try:
    api = HfApi(token=os.environ["HF_TOKEN"])
    user = api.whoami()
    print(f"  ✓ HF Auth OK: {user.get('name', 'unknown')}")
except Exception as e:
    print(f"  ✗ HF Auth failed: {e}")
    import sys; sys.exit(1)
EOF
    [ $? -ne 0 ] && EXIT_CODE=1
else
    warn "HF_TOKEN not set. Required for HF Hub upload."
fi

# ── W&B Auth ──────────────────────────────────────────────────────────────────
echo ""
echo "[ W&B Auth ]"
if [[ -n "${WANDB_KEY:-}" ]]; then
    python3 -c "
import os, wandb
try:
    wandb.login(key=os.environ.get('WANDB_KEY', ''), relogin=True)
    print('  ✓ W&B auth OK')
except Exception as e:
    print(f'  ⚠ W&B auth issue: {e}')
" 2>/dev/null || warn "W&B auth check failed."
else
    warn "WANDB_KEY not set. W&B logging will be disabled."
fi

# ── Data Files ────────────────────────────────────────────────────────────────
echo ""
echo "[ Data Files ]"
for f in "${ROOT_DIR}/config/training_config.yaml" "${ROOT_DIR}/config/eval_config.yaml"; do
    if [[ -f "$f" ]]; then
        pass "$(basename $f)"
    else
        fail "$(basename $f) not found at $f"
    fi
done

# ── Disk Space ────────────────────────────────────────────────────────────────
echo ""
echo "[ Disk Space ]"
AVAIL_GB=$(df -BG "${ROOT_DIR}" | awk 'NR==2 {gsub("G",""); print $4}')
if [[ "${AVAIL_GB}" -ge 200 ]]; then
    pass "Available disk: ${AVAIL_GB} GB"
else
    warn "Low disk space: ${AVAIL_GB} GB available (recommend 200+ GB for checkpoints)"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════"
if [[ "${EXIT_CODE}" -eq 0 ]]; then
    echo -e "  ${GREEN}✅ All critical checks passed!${NC}"
    echo "  Ready to run: bash scripts/run_pipeline.sh"
else
    echo -e "  ${RED}❌ Some checks failed. Review above errors.${NC}"
fi
echo "════════════════════════════════════════"

exit "${EXIT_CODE}"
