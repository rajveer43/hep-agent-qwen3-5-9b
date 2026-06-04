# Publishing Guide

## Pre-Publication Checklist

- [ ] Training complete, `checkpoints/final/` exists
- [ ] Eval results generated in `evaluation/results/`
- [ ] `.env` contains valid `HF_TOKEN` with write access
- [ ] `HF_USERNAME` set correctly
- [ ] No sensitive files in model directory (checked by upload script)
- [ ] Model card template filled (`deployment/model_card_template.md`)

## Quick Upload

```bash
python3 deployment/upload_to_hf.py \
  --model-dir ./checkpoints/final \
  --hf-username rajveer43 \
  --repo-name hep-agent-qwen3.5-9b-mi300x \
  --eval-results-dir ./evaluation/results/<timestamp> \
  --training-config ./config/training_config.yaml \
  --version v0.1.0
```

## Versioning

Use semantic versioning:
- `v0.1.0` — Initial release
- `v0.1.1` — Bug fix / minor improvement
- `v0.2.0` — New training data or significantly different config
- `v1.0.0` — Production-ready, fully evaluated

## After Upload

1. Verify the upload worked:
   ```bash
   python3 deployment/download_from_hf.py --repo-id rajveer43/hep-agent-qwen3.5-9b-mi300x
   ```

2. Update the model card at `https://huggingface.co/rajveer43/hep-agent-qwen3.5-9b-mi300x`

3. Tag the git commit:
   ```bash
   git tag -a v0.1.0 -m "Published hep-agent-qwen3.5-9b-mi300x v0.1.0"
   git push origin v0.1.0
   ```

## Model Card Requirements (HF Community Standards)

The auto-generated model card includes:
- ✅ Base model attribution
- ✅ License (Apache 2.0)
- ✅ Training data description
- ✅ Evaluation results table
- ✅ Usage code example
- ✅ Intended use and limitations
- ✅ Citation BibTeX

## Private vs Public

By default, repositories are **public**. To create a private repo:
```bash
python3 deployment/upload_to_hf.py ... --private
```
Note: Private models cannot be used via vLLM without authentication.
