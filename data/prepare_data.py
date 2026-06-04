"""
prepare_data.py — Master data preparation orchestrator for HEP-Agent.

Downloads from all HEP data sources in parallel, validates, deduplicates,
and produces stratified train/val/test splits in ChatML (or Gemma) format.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

# Local imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.formatters.chatml_format import ChatMLFormatter
from data.formatters.gemma_format import GemmaFormatter
from data.sources.arxiv_hep import ArxivHEPSource
from data.sources.cms_open_data import CMSOpenDataSource
from data.sources.inspire_hep import InspireHEPSource
from data.sources.pdg_data import PDGDataSource
from data.sources.synthetic_qa import SyntheticQASource
from data.validators.data_quality import DataQualityValidator

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("prepare_data")


TOPIC_CATEGORIES = [
    "detectors",
    "particles",
    "kinematics",
    "theory",
    "experimental_methods",
]


def hash_file(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def stratified_split(
    examples: List[Dict[str, Any]],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List, List, List]:
    """Stratified split across topic categories.

    Args:
        examples: List of example dicts with 'topic' field.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation. Test = 1 - train - val.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train, val, test) lists.
    """
    rng = random.Random(seed)

    by_topic: Dict[str, List] = {t: [] for t in TOPIC_CATEGORIES}
    by_topic["other"] = []

    for ex in examples:
        topic = ex.get("topic", "other")
        if topic in by_topic:
            by_topic[topic].append(ex)
        else:
            by_topic["other"].append(ex)

    train, val, test = [], [], []
    for topic, items in by_topic.items():
        if not items:
            continue
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return train, val, test


def write_jsonl(examples: List[Dict], path: Path) -> None:
    """Write list of dicts to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    logger.info("Wrote %d examples to %s", len(examples), path)


def write_manifest(
    splits: Dict[str, Path],
    stats: Dict[str, Any],
    output_dir: Path,
) -> None:
    """Write MANIFEST.json with file hashes and statistics."""
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {},
        "statistics": stats,
    }
    for split_name, path in splits.items():
        if path.exists():
            manifest["files"][split_name] = {
                "path": str(path),
                "sha256": hash_file(path),
                "num_examples": sum(1 for _ in open(path)),
            }
    manifest_path = output_dir / "MANIFEST.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Manifest written to %s", manifest_path)


async def fetch_all_sources(
    config: Dict[str, Any],
    cache_dir: Path,
) -> List[Dict[str, Any]]:
    """Fetch data from all sources concurrently.

    Args:
        config: Training configuration dict.
        cache_dir: Directory for caching raw downloads.

    Returns:
        Combined list of raw examples from all sources.
    """
    sources = [
        ArxivHEPSource(
            cache_dir=cache_dir / "arxiv",
            target_papers=config.get("arxiv_papers_target", 10000),
        ),
        InspireHEPSource(
            cache_dir=cache_dir / "inspire",
            target_records=config.get("inspire_records_target", 15000),
        ),
        CMSOpenDataSource(cache_dir=cache_dir / "cms"),
        PDGDataSource(cache_dir=cache_dir / "pdg"),
        SyntheticQASource(num_examples=20000, seed=42),
    ]

    logger.info("Fetching data from %d sources in parallel...", len(sources))
    tasks = [source.fetch() for source in sources]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_examples: List[Dict] = []
    for source, result in zip(sources, results):
        if isinstance(result, Exception):
            logger.error("Source %s failed: %s", source.__class__.__name__, result)
            continue
        logger.info("  %s: %d examples", source.__class__.__name__, len(result))
        all_examples.extend(result)

    logger.info("Total raw examples: %d", len(all_examples))
    return all_examples


def main(args: argparse.Namespace) -> None:
    """Main data preparation pipeline."""
    run_id = f"data_{int(time.time())}"
    logger.info("=== Data Preparation Pipeline (run_id=%s) ===", run_id)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    config_path = Path(args.config) if args.config else Path("config/training_config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Select formatter
    model_name = args.base_model or config["model"]["base_model"]
    if "gemma" in model_name.lower():
        formatter = GemmaFormatter()
        logger.info("Using Gemma chat format (model: %s)", model_name)
    else:
        formatter = ChatMLFormatter()
        logger.info("Using ChatML format (model: %s)", model_name)

    # Step 1: Fetch data from all sources
    if not args.skip_download:
        all_raw = asyncio.run(fetch_all_sources(config.get("data", {}), cache_dir))
    else:
        logger.info("--skip-download set; loading from cache only...")
        all_raw = []
        for source_dir in cache_dir.iterdir():
            raw_path = source_dir / "raw_examples.jsonl"
            if raw_path.exists():
                with open(raw_path) as f:
                    for line in f:
                        all_raw.append(json.loads(line))
        logger.info("Loaded %d examples from cache.", len(all_raw))

    if len(all_raw) < 1000:
        logger.warning(
            "Only %d examples fetched. Check network access and API quotas.", len(all_raw)
        )

    # Step 2: Validate and filter
    logger.info("Running data quality validation...")
    validator = DataQualityValidator(
        minhash_threshold=float(os.getenv("MINHASH_THRESHOLD", "0.8")),
        min_length=int(os.getenv("MIN_EXAMPLE_LENGTH", "20")),
        max_length=int(os.getenv("MAX_EXAMPLE_LENGTH", "4000")),
    )
    validated = validator.validate_batch(all_raw, show_progress=True)
    logger.info(
        "Validation: %d/%d passed (%.1f%% kept)",
        len(validated),
        len(all_raw),
        100.0 * len(validated) / max(len(all_raw), 1),
    )

    if len(validated) < 1000:
        raise RuntimeError(
            f"Too few examples after validation ({len(validated)}). "
            "Check data sources and validation thresholds."
        )

    # Step 3: Format examples
    logger.info("Formatting examples with %s...", formatter.__class__.__name__)
    formatted = []
    skipped = 0
    for ex in tqdm(validated, desc="Formatting"):
        try:
            text = formatter.format(
                system=config["training"].get(
                    "system_prompt",
                    "You are an expert particle physicist.",
                ),
                user=ex["question"],
                assistant=ex["answer"],
            )
            formatted.append(
                {
                    "text": text,
                    "topic": ex.get("topic", "other"),
                    "source": ex.get("source", "unknown"),
                    "id": ex.get("id", hashlib.md5(text.encode()).hexdigest()[:12]),
                    "length": len(text),
                }
            )
        except (KeyError, ValueError) as e:
            skipped += 1
            logger.debug("Skipping malformed example: %s", e)

    logger.info("Formatted %d examples (%d skipped)", len(formatted), skipped)

    # Step 4: Stratified split
    logger.info("Creating stratified splits (80/10/10)...")
    train, val, test = stratified_split(formatted, train_ratio=0.80, val_ratio=0.10)
    logger.info(
        "Split: train=%d  val=%d  test=%d", len(train), len(val), len(test)
    )

    # Step 5: Write outputs
    split_paths = {
        "train": output_dir / "train.jsonl",
        "val": output_dir / "val.jsonl",
        "test": output_dir / "test.jsonl",
    }
    write_jsonl(train, split_paths["train"])
    write_jsonl(val, split_paths["val"])
    write_jsonl(test, split_paths["test"])

    # Step 6: Write manifest
    stats = {
        "run_id": run_id,
        "total_raw": len(all_raw),
        "total_validated": len(validated),
        "total_formatted": len(formatted),
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "formatter": formatter.__class__.__name__,
        "base_model": model_name,
        "topics": {t: sum(1 for ex in formatted if ex["topic"] == t) for t in TOPIC_CATEGORIES},
        "validator_stats": validator.get_stats(),
    }
    write_manifest(split_paths, stats, output_dir)

    logger.info("=== Data preparation complete ===")
    logger.info("Train: %s", split_paths["train"])
    logger.info("Val:   %s", split_paths["val"])
    logger.info("Test:  %s", split_paths["test"])


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare HEP training data from multiple sources.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default="./data/processed",
        help="Directory for processed output files.",
    )
    parser.add_argument(
        "--cache-dir",
        default="./data/cache",
        help="Directory for caching raw downloads.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to training_config.yaml. Defaults to config/training_config.yaml.",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Base model name (determines formatter). Overrides config.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading; load from cache only.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    main(args)
