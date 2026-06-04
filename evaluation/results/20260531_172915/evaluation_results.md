# HEP-Agent Evaluation Results

**Fine-tuned model:** `/root/hep-agent-mi300x/checkpoints/final`
**Base model:** `Qwen/Qwen3.5-9B`

## Benchmark Comparison

| Benchmark | Base (%) | Fine-tuned (%) | Delta |
|-----------|----------|----------------|-------|
| mmlu_full | 69.8 | 70.6 | +0.7 ⬆️ |
| arc_challenge | 71.1 | 71.8 | +0.7 ⬆️ |

## Notes
- Scores are percentages (0-100)
- ⬆️ = improvement > 0.5pp, ⬇️ = regression > 3pp
- Bootstrap 95% CIs computed with 1000 resamples

## Regression Check

✅ No significant regressions detected (>3pp threshold).