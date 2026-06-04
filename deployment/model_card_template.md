---
language: en
license: apache-2.0
tags:
  - physics
  - high-energy-physics
  - hep
  - particle-physics
  - fine-tuned
  - qwen3.5
  - amd-mi300x
  - rocm
base_model: {{BASE_MODEL}}
datasets:
  - arxiv-hep
  - inspire-hep
  - cms-open-data
  - pdg-particle-data
pipeline_tag: text-generation
library_name: transformers
---

# {{REPO_NAME}}

> **HEP domain expert** — Fine-tuned {{BASE_MODEL}} on High Energy Physics data.

This model is a full fine-tune of [{{BASE_MODEL}}](https://huggingface.co/{{BASE_MODEL}}) on a curated
corpus of High Energy Physics literature, experimental data, and synthetic Q&A.
Trained on a single AMD MI300X (192 GB HBM3, ROCm 7.0) using Unsloth acceleration.

**Training date:** {{DATE}}

## Model Overview

| Property | Value |
|----------|-------|
| Base model | `{{BASE_MODEL}}` |
| Fine-tuning type | Full fine-tune (NOT LoRA) |
| Hardware | 1× AMD MI300X (192 GB HBM3, ROCm 7.0) |
| Precision | bfloat16 |
| Context length | 2048 tokens |
| Training data | ~50K–100K HEP examples |
| Optimizer | AdamW 8-bit (bitsandbytes) |

## Evaluation Results

{{EVAL_TABLE}}

## Intended Use

This model is designed for:
- Answering questions about experimental and theoretical particle physics
- Explaining detector physics, collision analysis, and data analysis
- Solving quantitative physics problems (kinematics, cross-sections, decay calculations)
- Summarizing HEP papers and explaining their methodology

**Not intended for:**
- Real-time experimental analysis or ROOT file processing
- Safety-critical applications
- Medical or regulatory decisions

## Training Data

| Source | Volume | Description |
|--------|--------|-------------|
| arXiv hep-ph / hep-ex | ~10K papers → Q&A | Theory, phenomenology, experimental |
| INSPIRE-HEP | ~15K records | Paper summaries, detector data |
| CMS Open Data | ~5K examples | Collision analysis, ROOT metadata |
| PDG (Particle Data Group) | ~3K entries | Particle properties, decay modes |
| Synthetic Q&A | ~20K generated | Kinematics, formulas, calculations |

## Training Configuration

| Parameter | Value |
|-----------|-------|
{{TRAINING_PARAMS_TABLE}}

## Usage

### Basic Generation

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "{{USERNAME}}/{{REPO_NAME}}"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# ChatML format (for Qwen base)
prompt = """<|im_start|>system
You are an expert particle physicist.<|im_end|>
<|im_start|>user
What is the invariant mass of two photons with energies 62.5 GeV each, traveling back-to-back?<|im_end|>
<|im_start|>assistant
"""

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=300, do_sample=False)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### vLLM Server (Recommended for Production)

```bash
# Install vLLM with ROCm support
pip install vllm --extra-index-url https://download.pytorch.org/whl/rocm7.0

# Launch server
vllm serve {{USERNAME}}/{{REPO_NAME}} \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --port 8000
```

```python
from openai import OpenAI
client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
response = client.chat.completions.create(
    model="{{USERNAME}}/{{REPO_NAME}}",
    messages=[{"role": "user", "content": "Explain the CMS detector architecture."}],
    max_tokens=500,
)
print(response.choices[0].message.content)
```

## Limitations

- Knowledge cutoff reflects training data (primarily pre-2025 papers)
- May hallucinate specific numerical values; always verify against PDG/PDG Live
- Not trained for function-calling or tool-use tasks
- Quantitative calculations accurate to ~1-2% for common problems; verify for precision work
- Limited coverage of very recent experimental results

## Citation

```bibtex
@misc{hep-agent-mi300x-2026,
  title        = {HEP-Agent: Full Fine-Tuning of {{BASE_MODEL}} on High Energy Physics Data},
  author       = {Rathod, Rajveer},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/{{USERNAME}}/{{REPO_NAME}}}},
  note         = {Fine-tuned on AMD MI300X (ROCm 7.0) using Unsloth acceleration}
}
```

## License

Apache License 2.0.

Base model weights are subject to their own license:
[{{BASE_MODEL}} License](https://huggingface.co/{{BASE_MODEL}}/blob/main/LICENSE)
