"""
utils.py — Shared utilities for training: seeding, logging, checkpointing.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for full reproducibility.

    Sets Python, NumPy, PyTorch (CPU + CUDA/ROCm), and hash seeds.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Deterministic ops (may slow training; disable if not needed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    logger.info("Random seed set to %d", seed)


def setup_logging(
    run_id: str,
    log_dir: Path,
    level: int = logging.INFO,
) -> None:
    """Configure structured logging with both console and file handlers.

    Args:
        run_id: Unique run identifier included in log messages.
        log_dir: Directory for log files.
        level: Logging level (e.g., logging.INFO).
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{run_id}.log"

    fmt = f"%(asctime)s | %(levelname)-8s | run={run_id} | %(name)s | %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
        force=True,
    )
    logger.info("Logging initialized. Log file: %s", log_file)


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to YAML config file.

    Returns:
        Configuration dict.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        yaml.YAMLError: If config is malformed YAML.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logger.info("Loaded config from %s", config_path)
    return config


def get_latest_checkpoint(checkpoint_dir: Path) -> Optional[Path]:
    """Find the latest checkpoint directory for resuming training.

    Looks for directories matching 'checkpoint-*' and returns the one
    with the highest step number.

    Args:
        checkpoint_dir: Root checkpoint directory.

    Returns:
        Path to latest checkpoint directory, or None if none found.
    """
    if not checkpoint_dir.exists():
        return None
    checkpoints = sorted(
        [d for d in checkpoint_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    )
    if not checkpoints:
        return None
    latest = checkpoints[-1]
    logger.info("Found latest checkpoint: %s", latest)
    return latest


def log_memory_usage(tag: str = "") -> Dict[str, float]:
    """Log and return current GPU memory usage.

    Args:
        tag: Optional label for the log message.

    Returns:
        Dict with memory statistics in GB.
    """
    if not torch.cuda.is_available():
        return {}

    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    max_allocated = torch.cuda.max_memory_allocated() / 1e9

    label = f"[{tag}] " if tag else ""
    logger.info(
        "%sGPU memory: allocated=%.2f GB  reserved=%.2f GB  peak=%.2f GB",
        label,
        allocated,
        reserved,
        max_allocated,
    )
    return {
        "allocated_gb": allocated,
        "reserved_gb": reserved,
        "peak_gb": max_allocated,
    }


def save_training_state(
    state: Dict[str, Any],
    output_dir: Path,
) -> None:
    """Save pipeline state to JSON for crash recovery.

    Args:
        state: State dict (must be JSON-serializable).
        output_dir: Directory to save state file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / ".pipeline_state.json"
    state["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(state_path, "w") as f:
        json.dump(state, f, indent=2)
    logger.debug("Pipeline state saved to %s", state_path)


def load_training_state(output_dir: Path) -> Optional[Dict[str, Any]]:
    """Load pipeline state from JSON if it exists.

    Args:
        output_dir: Directory containing state file.

    Returns:
        State dict or None if not found.
    """
    state_path = output_dir / ".pipeline_state.json"
    if not state_path.exists():
        return None
    with open(state_path) as f:
        state = json.load(f)
    logger.info("Resumed pipeline state from %s", state_path)
    return state


def get_run_id(prefix: str = "train") -> str:
    """Generate a unique run ID based on timestamp.

    Args:
        prefix: Prefix string for the run ID.

    Returns:
        Run ID string, e.g., 'train_20260531_143022'.
    """
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"


def verify_tokenizer_roundtrip(tokenizer: Any, physics_texts: Optional[list] = None) -> bool:
    """Verify tokenizer encodes and decodes physics text losslessly.

    Tests that encode → decode is identity for physics-specific notation
    including Greek letters, subscripts, and LaTeX-like expressions.

    Args:
        tokenizer: HuggingFace tokenizer.
        physics_texts: Optional list of test strings. Uses defaults if None.

    Returns:
        True if all round-trip tests pass.

    Raises:
        AssertionError: If any round-trip test fails.
    """
    test_texts = physics_texts or [
        "The invariant mass M² = E² - |p⃗|² = m²c⁴",
        "αs(MZ²) = 0.1180 ± 0.0009",
        "σ(pp→H) ≈ 48.6 pb at √s = 13 TeV",
        "Γ(Z→e⁺e⁻) = 83.92 ± 0.12 MeV",
        "dσ/dΩ = |f(θ,φ)|² at θ = π/3",
        "p_T = 100 GeV, η = -2.4, φ = 1.57 rad",
        "H⁰ → b b̄ (BR ≈ 58.2%)",
        "ψ(r,t) = e^{iS/ℏ}",
    ]

    all_passed = True
    failures = []

    for text in test_texts:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(tokens, skip_special_tokens=True)
        # Allow minor whitespace normalization
        if decoded.strip() != text.strip():
            failures.append(f"  FAIL: '{text}' → '{decoded}'")
            all_passed = False

    if failures:
        logger.warning(
            "Tokenizer round-trip FAILURES (%d/%d):\n%s",
            len(failures),
            len(test_texts),
            "\n".join(failures),
        )
        logger.warning(
            "Physics notation may be tokenized suboptimally. "
            "Consider vocab extension if failures are frequent."
        )
    else:
        logger.info("Tokenizer round-trip: ALL %d tests passed ✓", len(test_texts))

    # Log tokenization details for first few texts
    for text in test_texts[:3]:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        logger.debug(
            "Tokenization: '%s' → %d tokens", text[:50], len(tokens)
        )

    return all_passed


def estimate_training_time(
    num_examples: int,
    num_epochs: int,
    tokens_per_sec: float = 8000,
    sequence_length: int = 2048,
    batch_size: int = 4,
    grad_accum: int = 8,
) -> Dict[str, float]:
    """Estimate total training time.

    Args:
        num_examples: Number of training examples.
        num_epochs: Number of training epochs.
        tokens_per_sec: Estimated tokens/second throughput.
        sequence_length: Max sequence length.
        batch_size: Per-device batch size.
        grad_accum: Gradient accumulation steps.

    Returns:
        Dict with time estimates in hours.
    """
    total_tokens = num_examples * num_epochs * sequence_length
    total_seconds = total_tokens / tokens_per_sec
    total_hours = total_seconds / 3600

    steps = (num_examples * num_epochs) // (batch_size * grad_accum)

    return {
        "total_hours": round(total_hours, 2),
        "total_steps": steps,
        "tokens_per_step": batch_size * grad_accum * sequence_length,
        "total_tokens_B": round(total_tokens / 1e9, 3),
    }
