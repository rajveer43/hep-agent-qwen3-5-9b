"""
run_all_benchmarks.py — Master evaluation orchestrator.

Runs all standard + custom physics benchmarks for base model and
fine-tuned model side-by-side, then generates comparison report.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))

load_dotenv()
logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)


def run_lm_eval_benchmark(
    model_path: str,
    task: str,
    num_fewshot: int = 0,
    batch_size: int = 8,
    output_path: Optional[Path] = None,
    subsets: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run a benchmark via lm-evaluation-harness.

    Args:
        model_path: Path or HF model ID to evaluate.
        task: lm-eval task name.
        num_fewshot: Number of few-shot examples.
        batch_size: Evaluation batch size.
        output_path: Optional path to save results JSON.
        subsets: Optional list of task subsets (for MMLU, etc.).

    Returns:
        Dict of results keyed by metric name.
    """
    try:
        import lm_eval
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except ImportError as e:
        logger.error("lm-eval not installed: %s", e)
        return {"error": str(e)}

    tasks = subsets if subsets else [task]
    logger.info("Running lm-eval: task=%s  fewshot=%d  model=%s", task, num_fewshot, model_path)

    try:
        results = evaluator.simple_evaluate(
            model="hf",
            model_args=f"pretrained={model_path},dtype=bfloat16,trust_remote_code=True",
            tasks=tasks,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            device="cuda",
            verbosity="WARNING",
        )
    except Exception as e:
        logger.error("lm-eval failed for task %s: %s", task, e)
        return {"error": str(e), "task": task}

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

    return results.get("results", {})


def run_custom_benchmark(
    benchmark_module: str,
    model_path: str,
    config: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run a custom benchmark by importing its module.

    Args:
        benchmark_module: Python module path (e.g., 'evaluation.benchmarks.physics_qa').
        model_path: Model path or HF ID.
        config: Evaluation config dict.
        output_path: Optional path to save results.

    Returns:
        Results dict.
    """
    try:
        mod = importlib.import_module(benchmark_module)
        results = mod.run(model_path=model_path, config=config)
    except Exception as e:
        logger.error("Custom benchmark %s failed: %s", benchmark_module, e)
        return {"error": str(e)}

    if output_path and isinstance(results, dict):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

    return results


def evaluate_model(
    model_path: str,
    config: Dict[str, Any],
    output_dir: Path,
    run_label: str = "model",
    benchmarks_filter: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run all configured benchmarks for a single model.

    Args:
        model_path: Model path or HuggingFace ID.
        config: Evaluation config dict.
        output_dir: Directory for saving results.
        run_label: Label for this evaluation run (e.g., 'base' or 'finetuned').
        benchmarks_filter: If provided, only run these benchmark names.

    Returns:
        Combined results dict with all benchmark scores.
    """
    all_results: Dict[str, Any] = {
        "model": model_path,
        "label": run_label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmarks": {},
    }

    benchmarks = config.get("benchmarks", {})
    custom_benchmarks = config.get("custom_benchmarks", {})
    batch_size = config.get("general", {}).get("batch_size", 8)

    # Standard benchmarks via lm-eval
    for bench_name, bench_cfg in benchmarks.items():
        if benchmarks_filter and bench_name not in benchmarks_filter:
            continue

        logger.info("[%s] Running benchmark: %s", run_label, bench_name)
        t0 = time.time()

        subsets = bench_cfg.get("subsets")
        if isinstance(subsets, str) and subsets == "all":
            subsets = None
        elif isinstance(subsets, list):
            pass

        task = bench_cfg.get("harness_task", bench_name)
        num_fewshot = bench_cfg.get("num_fewshot", 0)

        out_path = output_dir / run_label / f"{bench_name}.json"
        results = run_lm_eval_benchmark(
            model_path=model_path,
            task=task,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            output_path=out_path,
            subsets=subsets,
        )
        all_results["benchmarks"][bench_name] = {
            "config": bench_cfg,
            "results": results,
            "elapsed_s": round(time.time() - t0, 1),
        }
        logger.info("[%s] %s: %.1fs", run_label, bench_name, time.time() - t0)

    # Custom physics benchmarks
    for bench_name, bench_cfg in custom_benchmarks.items():
        if benchmarks_filter and bench_name not in benchmarks_filter:
            continue

        logger.info("[%s] Running custom benchmark: %s", run_label, bench_name)
        t0 = time.time()
        module = f"evaluation.benchmarks.{bench_name}"
        out_path = output_dir / run_label / f"{bench_name}_custom.json"

        results = run_custom_benchmark(
            benchmark_module=module,
            model_path=model_path,
            config={**config, "benchmark_config": bench_cfg},
            output_path=out_path,
        )
        all_results["benchmarks"][bench_name] = {
            "config": bench_cfg,
            "results": results,
            "elapsed_s": round(time.time() - t0, 1),
        }

    return all_results


def main(args: argparse.Namespace) -> None:
    """Run full evaluation suite."""
    config_path = Path(args.config) if args.config else Path("config/eval_config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config.get("general", {}).get("output_dir", "./evaluation/results")) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks_filter = args.benchmarks.split(",") if args.benchmarks and args.benchmarks != "all" else None
    logger.info("Evaluation output: %s", output_dir)

    all_eval_results: Dict[str, Any] = {"timestamp": timestamp, "models": {}}

    # Evaluate fine-tuned model
    ft_model = args.finetuned_model or config.get("finetuned_model")
    if not ft_model:
        logger.error("--finetuned-model required for evaluation.")
        sys.exit(1)

    logger.info("=== Evaluating fine-tuned model: %s ===", ft_model)
    ft_results = evaluate_model(
        model_path=ft_model,
        config=config,
        output_dir=output_dir,
        run_label="finetuned",
        benchmarks_filter=benchmarks_filter,
    )
    all_eval_results["models"]["finetuned"] = ft_results

    # Optionally evaluate base model for comparison
    base_model = args.base_model or config.get("base_model")
    if base_model and not args.skip_base:
        logger.info("=== Evaluating base model: %s ===", base_model)
        base_results = evaluate_model(
            model_path=base_model,
            config=config,
            output_dir=output_dir,
            run_label="base",
            benchmarks_filter=benchmarks_filter,
        )
        all_eval_results["models"]["base"] = base_results

    # Save combined results
    combined_path = output_dir / "all_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_eval_results, f, indent=2, default=str)
    logger.info("Combined results saved to %s", combined_path)

    # Generate report
    if not args.skip_report:
        logger.info("Generating evaluation report...")
        try:
            from evaluation.reports.generate_report import generate_report
            generate_report(
                results=all_eval_results,
                output_dir=output_dir,
                config=config,
            )
        except Exception as e:
            logger.error("Report generation failed: %s", e)

    logger.info("=== Evaluation complete. Results: %s ===", output_dir)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run all benchmarks for base + fine-tuned model comparison.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--finetuned-model", default=None, help="Path to fine-tuned model.")
    parser.add_argument("--base-model", default=None, help="Base model for comparison.")
    parser.add_argument("--config", default=None, help="Path to eval_config.yaml.")
    parser.add_argument(
        "--benchmarks",
        default="all",
        help="Comma-separated benchmark names, or 'all'.",
    )
    parser.add_argument("--skip-base", action="store_true", help="Skip base model evaluation.")
    parser.add_argument("--skip-report", action="store_true", help="Skip report generation.")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    main(args)
