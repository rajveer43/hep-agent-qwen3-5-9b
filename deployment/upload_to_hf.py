"""
upload_to_hf.py — Upload fine-tuned model, tokenizer, and model card to HuggingFace Hub.

Validates no secrets, uses safetensors, generates model card from template,
and creates a semantic version git tag (v0.1.0).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo, upload_folder

load_dotenv()
logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

# Files/patterns that must never be uploaded
SENSITIVE_PATTERNS = [
    r"\.env$",
    r"\.env\.local$",
    r"secrets\.json",
    r"credentials\.json",
    r"api_key",
    r"private_key",
    r"\.pem$",
    r"\.key$",
    r"wandb.*\.json",
    r"pipeline_state\.json",
]


def _validate_no_secrets(model_dir: Path) -> None:
    """Scan model directory for sensitive files before upload.

    Args:
        model_dir: Directory to scan.

    Raises:
        RuntimeError: If any sensitive files are found.
    """
    suspicious = []
    for path in model_dir.rglob("*"):
        if path.is_file():
            for pattern in SENSITIVE_PATTERNS:
                if re.search(pattern, str(path), re.IGNORECASE):
                    suspicious.append(str(path))
                    break

    if suspicious:
        raise RuntimeError(
            f"Sensitive files detected in upload directory:\n"
            + "\n".join(f"  {p}" for p in suspicious)
            + "\nRemove these files before uploading."
        )
    logger.info("Security scan passed: no sensitive files detected.")


def _generate_model_card(
    username: str,
    repo_name: str,
    base_model: str,
    eval_results: Optional[Dict[str, Any]],
    training_config: Optional[Dict[str, Any]],
    card_template_path: Path,
) -> str:
    """Generate model card content by filling the template.

    Args:
        username: HuggingFace username.
        repo_name: Repository name.
        base_model: Base model name.
        eval_results: Evaluation results dict (optional).
        training_config: Training config dict (optional).
        card_template_path: Path to model_card_template.md.

    Returns:
        Filled model card string.
    """
    if card_template_path.exists():
        template = card_template_path.read_text(encoding="utf-8")
    else:
        template = _default_card_template()

    # Build eval table
    eval_table = "| Benchmark | Score |\n|-----------|-------|\n"
    if eval_results:
        for bench, data in eval_results.get("benchmarks", {}).items():
            metrics = data.get("metrics", {}) if isinstance(data, dict) else {}
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    eval_table += f"| {bench} {k} | {v:.4f} |\n"

    # Build training params table
    train_table = ""
    if training_config:
        t = training_config.get("training", {})
        train_table = (
            f"| learning_rate | {t.get('learning_rate', 5e-6)} |\n"
            f"| num_epochs | {t.get('num_train_epochs', 3)} |\n"
            f"| batch_size (effective) | {t.get('per_device_train_batch_size', 4) * t.get('gradient_accumulation_steps', 8)} |\n"
            f"| sequence_length | {training_config.get('model', {}).get('sequence_length', 2048)} |\n"
            f"| optimizer | {t.get('optim', 'adamw_8bit')} |\n"
        )

    card = template.replace("{{USERNAME}}", username)
    card = card.replace("{{REPO_NAME}}", repo_name)
    card = card.replace("{{BASE_MODEL}}", base_model)
    card = card.replace("{{EVAL_TABLE}}", eval_table)
    card = card.replace("{{TRAINING_PARAMS_TABLE}}", train_table)
    card = card.replace("{{DATE}}", time.strftime("%Y-%m-%d"))
    return card


def _default_card_template() -> str:
    """Return a minimal model card template."""
    return """---
language: en
license: apache-2.0
tags:
  - physics
  - high-energy-physics
  - hep
  - fine-tuned
  - {{BASE_MODEL}}
base_model: {{BASE_MODEL}}
---

# {{REPO_NAME}}

Fine-tuned **{{BASE_MODEL}}** on High Energy Physics (HEP) data.

**Training date:** {{DATE}}

## Evaluation Results

{{EVAL_TABLE}}

## Training Configuration

| Parameter | Value |
|-----------|-------|
{{TRAINING_PARAMS_TABLE}}

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{{USERNAME}}/{{REPO_NAME}}")
tokenizer = AutoTokenizer.from_pretrained("{{USERNAME}}/{{REPO_NAME}}")
```

## Citation

```bibtex
@misc{hep-agent-mi300x-2026,
  title = {HEP-Agent: Fine-tuned LLM for High Energy Physics},
  author = {{{USERNAME}}},
  year = {2026},
  howpublished = {\\url{https://huggingface.co/{{USERNAME}}/{{REPO_NAME}}}}
}
```

## License

Apache 2.0
"""


def upload_model(
    model_dir: Path,
    username: str,
    repo_name: str,
    token: str,
    version: str = "v0.1.0",
    eval_results_dir: Optional[Path] = None,
    card_template_path: Optional[Path] = None,
    training_config_path: Optional[Path] = None,
    private: bool = False,
) -> str:
    """Upload model to HuggingFace Hub with model card and eval results.

    Args:
        model_dir: Local directory containing model weights and tokenizer.
        username: HuggingFace username.
        repo_name: Repository name (without username prefix).
        token: HuggingFace API token with write access.
        version: Semantic version tag (e.g., 'v0.1.0').
        eval_results_dir: Optional directory with evaluation result files.
        card_template_path: Path to model card template.
        training_config_path: Path to training config YAML.
        private: Whether to create a private repository.

    Returns:
        URL of the published model repository.

    Raises:
        RuntimeError: If upload fails or sensitive files are detected.
    """
    repo_id = f"{username}/{repo_name}"
    logger.info("=== Uploading to HuggingFace Hub: %s ===", repo_id)

    # Security scan
    _validate_no_secrets(model_dir)

    # Load eval results and training config (for model card)
    eval_results = None
    if eval_results_dir and eval_results_dir.exists():
        combined_path = eval_results_dir / "all_results.json"
        if combined_path.exists():
            with open(combined_path) as f:
                all_results = json.load(f)
            eval_results = all_results.get("models", {}).get("finetuned", {})

    training_config = None
    if training_config_path and training_config_path.exists():
        import yaml
        with open(training_config_path) as f:
            training_config = yaml.safe_load(f)

    # Generate model card
    base_model = training_config.get("model", {}).get("base_model", "Qwen/Qwen3.5-9B") \
        if training_config else "Qwen/Qwen3.5-9B"
    template_path = card_template_path or (Path(__file__).parent / "model_card_template.md")

    model_card = _generate_model_card(
        username=username,
        repo_name=repo_name,
        base_model=base_model,
        eval_results=eval_results,
        training_config=training_config,
        card_template_path=template_path,
    )

    # Write model card to model_dir
    card_path = model_dir / "README.md"
    card_path.write_text(model_card, encoding="utf-8")
    logger.info("Model card written to %s", card_path)

    # Copy evaluation reports if available
    if eval_results_dir and eval_results_dir.exists():
        for fname in ["evaluation_results.md", "benchmark_charts.html", "report_summary.json"]:
            src = eval_results_dir / fname
            if src.exists():
                import shutil
                shutil.copy(src, model_dir / fname)
                logger.info("Copied %s to model directory.", fname)

    # Create repo
    api = HfApi(token=token)
    try:
        create_repo(
            repo_id=repo_id,
            token=token,
            exist_ok=True,
            private=private,
            repo_type="model",
        )
        logger.info("Repository created/confirmed: %s", repo_id)
    except Exception as e:
        raise RuntimeError(f"Failed to create repo {repo_id}: {e}") from e

    # Upload all model files
    logger.info("Uploading model files from %s...", model_dir)
    ignore_patterns = ["*.log", "*.tmp", "optimizer.pt", "scheduler.pt"]

    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=ignore_patterns,
        commit_message=f"Upload HEP-Agent fine-tuned model {version}",
    )
    logger.info("Upload complete.")

    # Create version tag
    try:
        api.create_tag(
            repo_id=repo_id,
            tag=version,
            repo_type="model",
            message=f"Release {version}: HEP fine-tuned {base_model}",
        )
        logger.info("Tag created: %s", version)
    except Exception as e:
        logger.warning("Could not create tag %s (may already exist): %s", version, e)

    repo_url = f"https://huggingface.co/{repo_id}"
    logger.info("=== Model published: %s ===", repo_url)
    return repo_url


def main(args: argparse.Namespace) -> None:
    """Main upload entry point."""
    token = args.hf_token or os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN required. Set --hf-token or export HF_TOKEN=...")

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    username = args.hf_username or os.getenv("HF_USERNAME", "")
    if not username:
        raise ValueError("--hf-username required")

    repo_name = args.repo_name or os.getenv("HF_REPO_NAME", "hep-agent-qwen3.5-9b-mi300x")

    eval_results_dir = Path(args.eval_results_dir) if args.eval_results_dir else None

    url = upload_model(
        model_dir=model_dir,
        username=username,
        repo_name=repo_name,
        token=token,
        version=args.version,
        eval_results_dir=eval_results_dir,
        card_template_path=Path(args.card_template) if args.card_template else None,
        training_config_path=Path(args.training_config) if args.training_config else None,
        private=args.private,
    )
    print(f"\nModel published: {url}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Upload fine-tuned model to HuggingFace Hub.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-dir", required=True, help="Local directory with model weights.")
    parser.add_argument("--hf-username", default=None, help="HF username.")
    parser.add_argument("--repo-name", default=None, help="HF repo name.")
    parser.add_argument("--hf-token", default=None, help="HF token.")
    parser.add_argument("--version", default="v0.1.0", help="Semantic version tag.")
    parser.add_argument("--eval-results-dir", default=None, help="Dir with eval result files.")
    parser.add_argument("--card-template", default=None, help="Model card template path.")
    parser.add_argument("--training-config", default=None, help="Training config YAML path.")
    parser.add_argument("--private", action="store_true", help="Create private repository.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
