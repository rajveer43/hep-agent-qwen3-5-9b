# Troubleshooting Guide

## Table of Contents
1. [OOM / GPU Memory Errors](#oom--gpu-memory-errors)
2. [ROCm / HIP Errors](#rocm--hip-errors)
3. [Unsloth Issues](#unsloth-issues)
4. [Flash Attention Errors](#flash-attention-errors)
5. [Training Instability (NaN/Inf Loss)](#training-instability-naninf-loss)
6. [HuggingFace Auth Errors](#huggingface-auth-errors)
7. [vLLM ROCm Issues](#vllm-rocm-issues)
8. [Data Pipeline Failures](#data-pipeline-failures)
9. [Checkpoint/Resume Issues](#checkpointresume-issues)

---

## OOM / GPU Memory Errors

### Symptom
```
RuntimeError: HIP out of memory. Tried to allocate X GiB
```

### Root Cause
Peak memory exceeded 192 GB HBM3 (unlikely for Qwen3.5-9B, but possible with large batches).

### Fixes
1. **Reduce batch size**: In `config/training_config.yaml`:
   ```yaml
   per_device_train_batch_size: 2    # down from 4
   gradient_accumulation_steps: 16   # up from 8 (keeps effective batch = 32)
   ```
2. **Enable more aggressive GC**:
   ```yaml
   gradient_checkpointing_use_reentrant: false
   ```
3. **Reduce sequence length**:
   ```yaml
   sequence_length: 1024    # down from 2048
   ```
4. **Use QLoRA fallback**: `bash scripts/run_training_only.sh --qlora`
5. **Free GPU memory before training**: Kill other GPU processes.
   ```bash
   fuser -k /dev/dri/renderD128  # release GPU
   ```

---

## ROCm / HIP Errors

### Symptom
```
hipErrorNoBinaryForGpu: Unable to find code object for all current devices
```

### Fix
Set GFX version override:
```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```
Add to `.env`.

### Symptom
```
RuntimeError: Expected all tensors to be on the same device
```

### Fix
```bash
export HIP_VISIBLE_DEVICES=0
```

### Symptom: Slow memory allocation
```bash
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
```

---

## Unsloth Issues

### Symptom
```
ImportError: cannot import name 'FastLanguageModel' from 'unsloth'
```

### Fix
The pipeline auto-falls-back to HF Transformers. To manually force fallback:
```bash
export USE_UNSLOTH=0
```

### Symptom: Unsloth ROCm kernel build failure
```
CUDA compilation failed
```

### Fix
Unsloth's custom CUDA kernels may not compile on all ROCm versions. Force fallback:
```bash
export USE_UNSLOTH=0
export USE_FLASH_ATTN=0
```
Training will work but be 2-5× slower.

---

## Flash Attention Errors

### Symptom
```
NotImplementedError: Flash Attention is not supported on this device
```

### Fix
```bash
export USE_FLASH_ATTN=0
```
Or in `config/training_config.yaml`:
```yaml
model:
  attn_implementation: "eager"
```

### Alternative: CK (Composable Kernels) Flash Attention for ROCm
```bash
export ROCM_FA_IMPL=ck
pip install flash-attn --no-build-isolation
```

---

## Training Instability (NaN/Inf Loss)

### Symptom
Loss becomes NaN after N steps. `NaNInfDetectionCallback` fires repeatedly.

### Causes & Fixes

1. **Learning rate too high**: Reduce LR by 5-10×:
   ```yaml
   learning_rate: 5.0e-7    # was 5e-6
   ```

2. **Corrupted examples**: Run validation check:
   ```bash
   python3 data/validators/data_quality.py --check-only
   ```

3. **Gradient explosion**: Reduce `max_grad_norm`:
   ```yaml
   max_grad_norm: 0.5    # was 1.0
   ```

4. **bfloat16 overflow**: Very rare on MI300X but possible. Try:
   ```yaml
   bf16: false
   fp16: true
   ```

5. **Long sequences causing attention overflow**: Reduce `sequence_length: 1024`.

---

## HuggingFace Auth Errors

### Symptom
```
huggingface_hub.utils._errors.HfHubHTTPError: 401 Unauthorized
```

### Fix
```bash
huggingface-cli login --token $HF_TOKEN
# or
export HF_TOKEN=hf_your_token_here
python3 -c "from huggingface_hub import HfApi; HfApi(token='$HF_TOKEN').whoami()"
```

Ensure token has **write** access at https://huggingface.co/settings/tokens.

### Symptom: Repository not found
```
RepositoryNotFoundError: 404
```

The repo may be private. Use `--private` flag in `upload_to_hf.py`, or make it public first.

---

## vLLM ROCm Issues

### Symptom: vLLM install fails
```bash
# Use ROCm-specific wheel
pip install vllm --extra-index-url https://download.pytorch.org/whl/rocm7.0

# Or use Docker
docker pull rocm/vllm:v0.17.1-rocm7.0
docker run --device /dev/kfd --device /dev/dri -p 8000:8000 rocm/vllm:v0.17.1-rocm7.0 \
  serve rajveer43/hep-agent-qwen3.5-9b-mi300x --dtype bfloat16
```

### Symptom: vLLM OOM
Reduce `--max-model-len`:
```bash
python3 deployment/serve_vllm.py --max-model-len 2048  # down from 4096
```

### Symptom: Wrong GFX version
```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0
python3 deployment/serve_vllm.py ...
```

---

## Data Pipeline Failures

### Symptom: arXiv API rate limit
```
arxiv.exceptions.UnexpectedEmptyPageError
```
Reduce target papers:
```bash
export ARXIV_PAPERS_TARGET=5000   # down from 10000
```

### Symptom: INSPIRE-HEP timeout
The pipeline has retry logic. If persistent, skip INSPIRE:
Comment out `InspireHEPSource` in `data/prepare_data.py` and reduce target.

### Symptom: Too few examples after validation
```
RuntimeError: Too few examples after validation (N). Check data sources...
```
1. Check network access: `curl https://inspirehep.net/api/literature?q=find+k+Higgs`
2. Lower quality thresholds temporarily:
   ```bash
   export MINHASH_THRESHOLD=0.9   # less aggressive dedup
   export MIN_EXAMPLE_LENGTH=10   # allow shorter examples
   ```

---

## Checkpoint/Resume Issues

### Symptom: Training starts from scratch instead of resuming
Check that checkpoint directory exists:
```bash
ls checkpoints/checkpoint-*/
```
If empty, training starts fresh. This is correct behavior.

### Force fresh start (remove state):
```bash
rm -rf checkpoints/ .pipeline_state.json
```

### Symptom: Checkpoint loading error
```
ValueError: Can't load the model [...] in bfloat16
```
Ensure checkpoint was saved in same dtype. If migrating, re-save:
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("checkpoints/checkpoint-X", torch_dtype="auto")
model.save_pretrained("checkpoints/checkpoint-X-fixed")
```

---

## bitsandbytes ROCm

### Symptom
```
CUDA Setup failed despite GPU being available
```

Install ROCm-specific bitsandbytes:
```bash
pip install bitsandbytes --extra-index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0/
```

If still failing, use CPU Adam fallback:
```yaml
optim: "adamw_torch_fused"
```
This uses ~40 GB more memory but is always available.
