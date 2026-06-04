# Benchmark Results

This file documents expected and actual benchmark results.
Actual results are populated by `evaluation/reports/generate_report.py`.

## Expected Results (Estimates)

Based on similar 10B-class full fine-tune experiments on domain data:

| Benchmark | Base Qwen3.5-9B | Fine-tuned Target | Notes |
|-----------|----------------|-------------------|-------|
| MMLU Physics (avg) | ~72% | **80%+** | Direct domain benefit |
| MMLU Astronomy | ~75% | **82%+** | Closely related |
| MMLU Full (avg) | ~74% | ≥72% | ±2pp acceptable |
| ARC-Challenge | ~79% | ≥78% | Should not regress |
| SciQ | ~93% | ≥92% | Near ceiling |
| GSM8K | ~85% | ≥83% | Monitor math retention |
| MATH | ~55% | ≥53% | Physics needs strong math |
| TruthfulQA mc1 | ~55% | ≥53% | Monitor hallucination |
| HellaSwag | ~80% | ≥78% | Monitor forgetting |
| IFEval | ~72% | ≥70% | Monitor instruction following |
| BBQ | ~70% | ≥68% | Monitor bias |
| Custom HEP-QA (ROUGE-L) | ~0.25 | **0.40+** | Largest gain expected |
| Physics Calculations | ~40% | **65%+** | Quantitative improvement |

## Actual Results (Fill In After Training)

> Run `python3 evaluation/reports/generate_report.py` to auto-fill this section.

| Benchmark | Base | Fine-tuned | Delta |
|-----------|------|------------|-------|
| MMLU Physics avg | TBD | TBD | TBD |
| MMLU Full | TBD | TBD | TBD |
| ARC-Challenge | TBD | TBD | TBD |
| SciQ | TBD | TBD | TBD |
| GSM8K | TBD | TBD | TBD |
| MATH | TBD | TBD | TBD |
| TruthfulQA mc1 | TBD | TBD | TBD |
| HellaSwag | TBD | TBD | TBD |
| IFEval | TBD | TBD | TBD |
| BBQ | TBD | TBD | TBD |
| Custom HEP-QA (ROUGE-L) | TBD | TBD | TBD |
| Physics Calculations | TBD | TBD | TBD |

## vLLM Inference Benchmark

| Metric | Value |
|--------|-------|
| TTFT p50 | TBD |
| TTFT p95 | TBD |
| Total latency p50 | TBD |
| Total latency p95 | TBD |
| Throughput (tok/s) | TBD |

## Notes on Interpretation

- **MMLU Physics**: conceptual_physics + college_physics + high_school_physics + astronomy average
- **Custom HEP-QA**: ROUGE-L on held-out test set from our pipeline
- **Physics Calculations**: Exact numeric match within 1% tolerance
- All scores are best-of-greedy-decode (temperature=0, do_sample=False)
- Bootstrap 95% CIs computed with 1000 resamples
