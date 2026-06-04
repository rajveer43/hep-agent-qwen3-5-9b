# HEP-Agent MI300X

Fine-tuning **Qwen/Qwen3.5-9B** on High Energy Physics data using a single AMD MI300X (192 GB HBM3),
evaluating against physics + general benchmarks, publishing to HuggingFace Hub, and serving via vLLM.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Hardware Requirements](#hardware-requirements)
3. [Memory Math](#memory-math)
4. [3-Command Quickstart](#3-command-quickstart)
5. [Pipeline Stages](#pipeline-stages)
6. [Configuration Guide](#configuration-guide)
7. [Data Sources](#data-sources)
8. [Model Selection Rationale](#model-selection-rationale)
9. [Training Strategy](#training-strategy)
10. [Evaluation Suite](#evaluation-suite)
11. [Deployment & Serving](#deployment--serving)
12. [Troubleshooting](#troubleshooting)
13. [Expected Results](#expected-results)
14. [Citation](#citation)
15. [License](#license)

---

## Project Overview

This project fine-tunes **Qwen/Qwen3.5-9B** (10B dense parameters) on a curated corpus of High Energy
Physics (HEP) data drawn from CMS Open Data, arXiv, INSPIRE-HEP, the Particle Data Group, and
synthetic Q&A generation. The goal is a production-grade domain expert that:

- Accurately answers questions about particle physics, detector systems, kinematics, and collider experiments
- Solves quantitative physics problems (invariant mass, 4-vectors, decay kinematics, cross-sections)
- Maintains general language capability (no catastrophic forgetting on MMLU / HellaSwag)
- Serves low-latency inference via vLLM on ROCm hardware

**Primary model:** `Qwen/Qwen3.5-9B` (ChatML format, strong math reasoning)  
**Fallback model:** `google/gemma-4-E4B-it` (if ROCm issues arise with Qwen)  
**Training method:** Full fine-tuning via Unsloth (ROCm-compatible path) or HF Transformers + Accelerate  
**Hardware:** 1× AMD MI300X, 192 GB HBM3, ROCm 7.0  
**Total GPU budget:** 15 hours

---

## Hardware Requirements

| Component | Requirement |
|-----------|-------------|
| GPU | AMD MI300X (192 GB HBM3) or equivalent |
| ROCm | 7.0+ |
| PyTorch | 2.6.0+rocm7.0 |
| CPU RAM | ≥ 64 GB (for data preprocessing) |
| NVMe Storage | ≥ 500 GB (checkpoints + data) |
| Network | Required for data download and HF Hub upload |

The pipeline also runs on NVIDIA A100/H100 (80 GB+) with minor changes: remove ROCm-specific env vars
and ensure `bitsandbytes` CUDA build is used instead of the ROCm build.

---

## Memory Math

### Qwen3.5-9B — Full Fine-Tune in bfloat16

```
Component                              Size
─────────────────────────────────────────────────────
Model weights (10B params × 2 B)      ~20 GB
Gradients (same dtype as weights)     ~20 GB
AdamW optimizer states (8-bit):
  momentum  (10B × 1 B, fp8)         ~10 GB
  variance  (10B × 1 B, fp8)         ~10 GB
Activations (seq=2048, bs=4,
  grad_checkpointing ON):             ~15 GB
Tokenizer / misc / CUDA kernels:      ~10 GB
─────────────────────────────────────────────────────
Total peak estimate:                  ~85 GB  ✅
Available (MI300X HBM3):              192 GB
Headroom:                             ~107 GB
```

Gradient checkpointing trades recomputation for ~5-8× activation memory reduction.
8-bit AdamW (bitsandbytes) halves optimizer state memory vs fp32 Adam.

### Larger Model Fallbacks

| Model | Peak (Full FT) | Strategy |
|-------|---------------|----------|
| Qwen3.5-27B | ~180 GB | QLoRA r64 + CPU offload |
| gemma-4-31B | ~260 GB | QLoRA r64 required |
| Qwen3.5-35B-A3B (MoE) | ~140 GB (active) | Experimental |

For QLoRA: use `training/train_qlora.py --base-model <model>`.

---

## 3-Command Quickstart

```bash
# 1. Clone and set up environment
git clone <repo_url> && cd hep-agent-mi300x
cp .env.example .env && vim .env   # Fill in HF_TOKEN, WANDB_KEY

# 2. Install dependencies and verify ROCm setup
bash setup.sh && bash scripts/verify_setup.sh

# 3. Run the full pipeline
bash scripts/run_pipeline.sh \
  --base-model Qwen/Qwen3.5-9B \
  --hf-username rajveer43 \
  --hf-token "$HF_TOKEN" \
  --wandb-key "$WANDB_KEY" \
  --run-hpo true \
  --benchmarks all
```

The pipeline is fully resumable: if interrupted, re-run the same command and it picks up from
`.pipeline_state.json`.

---

## Pipeline Stages

| Stage | Script | Time Budget | Description |
|-------|--------|-------------|-------------|
| 1. Setup verification | `scripts/verify_setup.sh` | 5 min | ROCm, GPU, deps, HF auth |
| 2. Data preparation | `data/prepare_data.py` | 30 min | Download, clean, deduplicate, format |
| 3. HPO sweep (optional) | `training/hpo_sweep.py` | 2 hours | Optuna ASHA, 5 trials × 500 steps |
| 4. Full fine-tuning | `training/train_full.py` | 9–11 hours | 3 epochs, Unsloth or HF native |
| 5. Evaluation | `evaluation/run_all_benchmarks.py` | 1.5 hours | All benchmarks, base vs FT |
| 6. HF Hub upload | `deployment/upload_to_hf.py` | 10 min | Model + tokenizer + card |
| 7. vLLM serving test | `deployment/test_vllm_inference.py` | 15 min | Latency + correctness |
| **Total** | | **~14 hours** | Buffer: ~1 hour |

Each stage produces a timestamped log in `logs/` and updates `.pipeline_state.json` for resume.

---

## Configuration Guide

All hyperparameters live in `config/`:

### `config/training_config.yaml`

```yaml
model:
  base_model: "Qwen/Qwen3.5-9B"
  sequence_length: 2048
  dtype: "bfloat16"

training:
  learning_rate: 5.0e-6
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 8        # effective batch = 32
  warmup_ratio: 0.10
  weight_decay: 0.01
  max_grad_norm: 1.0
  lr_scheduler_type: "cosine"
  save_steps: 500
  eval_steps: 250
  logging_steps: 10
```

### `config/eval_config.yaml`

Controls which benchmarks run, shot counts, and output paths.

### `config/hpo_config.yaml`

Optuna search space for LR, warmup_ratio, weight_decay, batch_size.

---

## Data Sources

| Source | Volume | Topics |
|--------|--------|--------|
| arXiv hep-ph / hep-ex | ~10K papers → Q&A | Theory, experiment, phenomenology |
| INSPIRE-HEP API | ~15K records | Paper summaries, detector info |
| CMS Open Data | ~5K examples | Collision analysis, ROOT metadata |
| PDG (Particle Data Group) | ~3K entries | Particle properties, decay modes |
| Synthetic Q&A | ~20K generated | Kinematics, cross-sections, formulas |
| **Total target** | **50K–100K examples** | Multi-topic HEP |

Data is split 80/10/10 (train/val/test) with stratification across:
`[detectors, particles, kinematics, theory, experimental_methods]`

---

## Model Selection Rationale

**Why Qwen/Qwen3.5-9B:**
- Dense 10B parameters → full FT fits comfortably in 85 GB peak (192 GB available)
- Best reasoning-to-cost ratio at ~10B scale (outperforms same-size competitors on MATH)
- Native ChatML format aligns with HEP Q&A instruction tuning
- Strong multilingual base (useful for non-English HEP literature)
- Excellent vLLM + ROCm support (tested at production scale)
- Unsloth supports Qwen architecture for 2-5× training speedup

**Why not LoRA/QLoRA for this model:**
- 85 GB peak << 192 GB available → no memory pressure argument for LoRA
- Full fine-tuning updates all weights → superior domain adaptation
- Avoids LoRA rank selection complexity and merging step

---

## Training Strategy

### Unsloth Path (Primary)
```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen3.5-9B",
    max_seq_length=2048,
    dtype=torch.bfloat16,
    full_finetuning=True,           # NOT LoRA
)
```
Unsloth provides: custom CUDA/ROCm kernels, flash attention 2, 2-5× faster training.

### HF Native Fallback
If Unsloth has ROCm build issues, falls back to:
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-9B",
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
)
```
With `accelerate` for multi-GPU readiness and `bitsandbytes` 8-bit Adam.

### Hyperparameters
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| LR | 5e-6 | Lower than LoRA; full FT is more sensitive |
| Scheduler | Cosine + 10% warmup | Smooth convergence, avoids early instability |
| Seq length | 2048 | Covers most HEP abstracts + answers |
| Eff. batch | 32 (4×8) | Standard for 10B-class models |
| Weight decay | 0.01 | Mild regularization |
| Grad clip | 1.0 | Prevents loss spikes on long physics texts |

---

## Evaluation Suite

### Standard Benchmarks (lm-evaluation-harness)
| Benchmark | Purpose |
|-----------|---------|
| MMLU (physics subsets) | Direct physics knowledge |
| MMLU (full) | Catastrophic forgetting check |
| ARC-Challenge | Scientific reasoning |
| SciQ | Science Q&A |
| GSM8K | Math reasoning |
| MATH | Advanced math |
| TruthfulQA mc1/mc2 | Hallucination resistance |
| HellaSwag | Commonsense (forgetting check) |
| IFEval | Instruction following |
| BBQ | Bias evaluation |

### Custom Physics Benchmarks
| Benchmark | Description |
|-----------|-------------|
| HEP-QA | Held-out test set from data pipeline |
| Physics Calculations | Invariant mass, 4-vectors, decay kinematics |

### LLM Judge
GPT-4o or Claude API scores open-ended answers on:
factual accuracy, physics rigor, reasoning quality, clarity (1–5 each).
Results cached by `hash(prompt + response)` to avoid re-running.

---

## Deployment & Serving

### HuggingFace Hub
Model is published as `{username}/hep-agent-qwen3.5-9b-mi300x` with:
- Full model weights (safetensors)
- Tokenizer and generation config
- Auto-generated model card with eval results
- Semantic version tag (v0.1.0)

### vLLM Serving
```bash
python deployment/serve_vllm.py \
  --model rajveer43/hep-agent-qwen3.5-9b-mi300x \
  --port 8000 \
  --dtype bfloat16
```
OpenAI-compatible API at `http://localhost:8000/v1/chat/completions`.
Health endpoint: `GET /health`. Prometheus metrics: `GET /metrics`.

---

## Troubleshooting

### OOM During Training
```
RuntimeError: HIP out of memory
```
**Fix:** Reduce `per_device_train_batch_size` to 2 (increase `gradient_accumulation_steps` to 16).
Or enable more aggressive gradient checkpointing: set `gradient_checkpointing_kwargs={"use_reentrant": False}`.

### ROCm Unsloth Build Issues
```
ImportError: cannot import name 'FastLanguageModel' from 'unsloth'
```
**Fix:** The pipeline auto-detects and falls back to HF native. To force fallback:
```bash
export USE_UNSLOTH=0
python training/train_full.py ...
```

### HuggingFace Auth Errors
```
huggingface_hub.utils._errors.RepositoryNotFoundError
```
**Fix:** Ensure `HF_TOKEN` has write access. Run `huggingface-cli login --token $HF_TOKEN`.

### vLLM ROCm Build
vLLM 0.17.1 ROCm requires specific build: `pip install vllm --extra-index-url https://download.pytorch.org/whl/rocm7.0`
Or use the official ROCm Docker image: `rocm/vllm:v0.17.1-rocm7.0`.

### Flash Attention 2 on ROCm
```
NotImplementedError: Flash Attention is not supported on this device
```
**Fix:** Install `flash-attn` from ROCm wheel or use `ROCM_FA_IMPL=ck` env var.
Fallback: set `attn_implementation="eager"` in config.

### Slow Data Download
Set `DATA_NUM_WORKERS=4` in `.env`. The pipeline uses async downloads with retry logic.
For arXiv rate limits, reduce `ARXIV_PAPERS_TARGET` in `config/training_config.yaml`.

### NaN Loss During Training
The `training/callbacks.py` auto-detects NaN/Inf and skips batches. If persistent:
1. Reduce LR by 10×
2. Check for corrupted examples: `python data/validators/data_quality.py --check-only`
3. Disable bf16 temporarily: set `fp16: true` in config (not recommended on MI300X)

### Checkpoint Resume
The pipeline always resumes from the latest checkpoint. To start fresh:
```bash
rm -rf checkpoints/ .pipeline_state.json
```

### bitsandbytes ROCm
bitsandbytes 0.43+ supports ROCm. If 8-bit Adam fails:
```bash
pip install bitsandbytes>=0.43.0 --extra-index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0/
```
Fallback: `optim: adamw_torch_fused` in config (fp32 optimizer states, ~40 GB more memory).

---

## Expected Results

Target improvements over base `Qwen3.5-9B` after 3-epoch HEP fine-tuning:

| Benchmark | Base (est.) | Fine-tuned Target | Notes |
|-----------|-------------|-------------------|-------|
| MMLU Physics avg | 72% | **80%+** | Direct domain benefit |
| MMLU Astronomy | 75% | **82%+** | Closely related |
| Custom HEP-QA | ~45% | **70%+** | Largest gain expected |
| Physics Calculations | ~40% | **65%+** | Quantitative improvement |
| GSM8K | 85% | ≥83% | Should not regress |
| MMLU Full | 74% | ≥72% | Slight regression acceptable |
| HellaSwag | 80% | ≥78% | Monitor for forgetting |
| TruthfulQA mc1 | 55% | ≥53% | Monitor |

**Note:** These are estimates. Actual results logged to `evaluation/results/{timestamp}/`.

---

## Citation

```bibtex
@misc{hep-agent-mi300x-2026,
  title        = {HEP-Agent: Full Fine-Tuning of Qwen3.5-9B on High Energy Physics Data},
  author       = {Rathod, Rajveer},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/rajveer43/hep-agent-qwen3.5-9b-mi300x}},
  note         = {Fine-tuned on AMD MI300X (ROCm 7.0) using Unsloth acceleration}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).

Base model weights are subject to their own licenses:
- Qwen3.5-9B: [Qwen License Agreement](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/LICENSE)
- Training data: subject to source licenses (arXiv CC-BY, CMS Open Data CC0, PDG public domain)
