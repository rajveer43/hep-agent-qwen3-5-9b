"""
download_from_hf.py — Download and verify a published model from HuggingFace Hub.
Loads the model, runs a quick HEP generation test to confirm end-to-end correctness.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()
logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

HEP_TEST_PROMPTS = [
    "What is the invariant mass of a system with two particles of equal energy 62.5 GeV "
    "traveling in opposite directions?",
    "Explain the Higgs mechanism in 2 sentences.",
    "What is αs(MZ) and what does it describe?",
]


def download_model(repo_id: str, local_dir: Path, token: str) -> Path:
    """Download all model files from HuggingFace Hub.

    Args:
        repo_id: HuggingFace repo ID (e.g., 'rajveer43/hep-agent-qwen3.5-9b-mi300x').
        local_dir: Local directory to save model files.
        token: HuggingFace API token.

    Returns:
        Path to downloaded model directory.
    """
    local_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading model %s to %s...", repo_id, local_dir)

    t0 = time.time()
    model_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        token=token,
        ignore_patterns=["*.log", "*.tmp"],
    )
    elapsed = time.time() - t0
    logger.info("Download complete in %.1f seconds. Path: %s", elapsed, model_path)
    return Path(model_path)


def verify_model(model_path: Path, token: str) -> bool:
    """Load model and run sanity generation checks.

    Args:
        model_path: Local path to downloaded model.
        token: HF token (for private models).

    Returns:
        True if all checks pass.

    Raises:
        RuntimeError: If model fails to load or generate.
    """
    logger.info("Loading model from %s for verification...", model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        token=token,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        token=token,
    )
    model.eval()
    logger.info("Model loaded successfully. Running generation tests...")

    # Detect format
    if "gemma" in str(model_path).lower():
        from data.formatters.gemma_format import GemmaFormatter
        formatter = GemmaFormatter()
    else:
        from data.formatters.chatml_format import ChatMLFormatter
        formatter = ChatMLFormatter()

    all_passed = True
    for i, question in enumerate(HEP_TEST_PROMPTS):
        prompt = formatter.get_prompt_only(question)
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        ).to(model.device)

        t0 = time.time()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        latency = time.time() - t0

        prompt_len = inputs["input_ids"].shape[1]
        response = tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True)
        n_tokens = output_ids.shape[1] - prompt_len
        throughput = n_tokens / latency

        logger.info(
            "Test %d/%d: generated %d tokens in %.2fs (%.1f tok/s)",
            i + 1,
            len(HEP_TEST_PROMPTS),
            n_tokens,
            latency,
            throughput,
        )
        logger.info("  Q: %s", question[:80])
        logger.info("  A: %s", response[:200])

        if n_tokens < 5:
            logger.error("Test %d generated too few tokens (%d). Model may be broken.", i + 1, n_tokens)
            all_passed = False

    if all_passed:
        logger.info("✅ All %d generation tests passed.", len(HEP_TEST_PROMPTS))
    else:
        logger.error("❌ Some generation tests failed.")

    return all_passed


def main(args: argparse.Namespace) -> None:
    """Main download and verify entry point."""
    token = args.hf_token or os.getenv("HF_TOKEN", "")

    repo_id = args.repo_id
    if not repo_id:
        username = os.getenv("HF_USERNAME", "")
        repo_name = os.getenv("HF_REPO_NAME", "hep-agent-qwen3.5-9b-mi300x")
        repo_id = f"{username}/{repo_name}"
        if not username:
            raise ValueError("--repo-id or HF_USERNAME env var required.")

    local_dir = Path(args.local_dir) / repo_id.replace("/", "_")
    model_path = download_model(repo_id, local_dir, token)

    if not args.skip_verify:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        passed = verify_model(model_path, token)
        sys.exit(0 if passed else 1)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Download and verify a published HEP-Agent model from HF Hub.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--repo-id", default=None, help="HF repo ID (username/repo-name).")
    parser.add_argument("--local-dir", default="./models_downloaded", help="Local download directory.")
    parser.add_argument("--hf-token", default=None, help="HF API token.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip generation verification.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
