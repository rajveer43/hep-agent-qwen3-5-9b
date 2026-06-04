# Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        hep-agent-mi300x                             │
├──────────┬──────────┬──────────┬──────────┬──────────┬─────────────┤
│   data/  │training/ │ eval/    │deploy/   │monitor/  │ scripts/    │
│ Pipeline │  Trainer │ Harness  │ vLLM     │ rocm-smi │ Orchestrate │
└──────────┴──────────┴──────────┴──────────┴──────────┴─────────────┘
         ↓                ↓             ↓          ↓
  JSONL splits    Checkpoints   Reports+JSON   OpenAI API
  + MANIFEST    (safetensors)  (MD + HTML)   http://0.0.0.0:8000
```

## Data Flow

```
[arXiv API]   [INSPIRE-HEP]   [CMS Open Data]   [PDG]   [Synthetic]
      ↓              ↓                ↓             ↓         ↓
  ┌──────────────────────────────────────────────────────────┐
  │               fetch() — async parallel                   │
  └──────────────────────────┬───────────────────────────────┘
                             ↓
                    DataQualityValidator
                 (MinHash dedup, length, lang, PII, toxicity)
                             ↓
                    ChatMLFormatter / GemmaFormatter
                             ↓
                    stratified_split (80/10/10)
                             ↓
              data/processed/{train,val,test}.jsonl
                   + MANIFEST.json (SHA-256 hashes)
```

## Training Flow

```
training_config.yaml
       ↓
  try: Unsloth FastLanguageModel (full_finetuning=True)
  except ImportError/ROCm error:
       → HF AutoModelForCausalLM + Accelerate
       ↓
  Trainer (HF)
  + NaNInfDetectionCallback
  + LossSpikeCallback
  + GradientNormCallback
  + MemoryProfilingCallback
       ↓
  checkpoints/checkpoint-{N}/   (every 500 steps)
  checkpoints/final/            (best val loss model)
```

## Evaluation Flow

```
run_all_benchmarks.py
       ↓
  ┌────────────────────────────────────────┐
  │  lm-eval for: MMLU, ARC, SciQ,        │
  │  GSM8K, MATH, TruthfulQA,             │
  │  HellaSwag, IFEval, BBQ               │
  └────────────────────────────────────────┘
       +
  ┌────────────────────────────────────────┐
  │  Custom: physics_qa.py                │
  │          physics_calculations.py      │
  │          llm_judge.py (Claude/GPT-4)  │
  └────────────────────────────────────────┘
       ↓
  evaluation/results/{timestamp}/
  ├── all_results.json
  ├── evaluation_results.md
  ├── benchmark_charts.html
  └── report_summary.json
```

## Key Design Decisions

### Why Unsloth first?
2-5× speedup with identical results. Falls back automatically to HF if ROCm build fails.

### Why not LoRA?
85 GB peak << 192 GB available. Full FT = all weights updated = better domain adaptation.

### Why 8-bit Adam?
Halves optimizer state memory (20 GB → 10 GB) vs fp32 Adam, negligible quality loss.

### Why gradient checkpointing?
Reduces activation memory ~5-8×, allowing larger batch sizes or longer sequences.

### Why ChatML format?
Qwen3.5-9B's native format. Avoids any format mismatch between pre-training and fine-tuning.
