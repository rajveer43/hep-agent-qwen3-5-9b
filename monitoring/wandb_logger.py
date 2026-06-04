"""
wandb_logger.py — W&B integration helpers for HEP-Agent training.
Provides structured logging, custom metrics, and system monitoring.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def init_wandb(
    project: str = "hep-agent-mi300x",
    run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    notes: Optional[str] = None,
) -> Optional[Any]:
    """Initialize a W&B run.

    Args:
        project: W&B project name.
        run_name: Optional run name.
        config: Config dict to log.
        tags: Optional list of tags.
        notes: Optional run notes.

    Returns:
        W&B run object or None if unavailable.
    """
    key = os.getenv("WANDB_KEY") or os.getenv("WANDB_API_KEY")
    if not key:
        logger.warning("WANDB_KEY not set. W&B logging disabled.")
        return None

    try:
        import wandb
        wandb.login(key=key)
        run = wandb.init(
            project=project,
            name=run_name,
            config=config or {},
            tags=tags or ["hep", "fine-tuning", "mi300x"],
            notes=notes,
            reinit=True,
        )
        logger.info("W&B run initialized: %s", run.url if run else "N/A")
        return run
    except Exception as e:
        logger.warning("W&B init failed: %s. Continuing without W&B.", e)
        return None


def log_gpu_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """Log GPU telemetry metrics to W&B.

    Args:
        metrics: Dict of metric_name → value.
        step: Optional global step.
    """
    try:
        import wandb
        if wandb.run:
            wandb.log({f"gpu/{k}": v for k, v in metrics.items()}, step=step)
    except Exception as e:
        logger.debug("W&B GPU log failed: %s", e)


def log_benchmark_results(results: Dict[str, Any], prefix: str = "eval") -> None:
    """Log benchmark evaluation results to W&B as a summary table.

    Args:
        results: Benchmark results dict.
        prefix: Metric name prefix.
    """
    try:
        import wandb
        if not wandb.run:
            return

        flat_metrics: Dict[str, float] = {}
        for bench_name, bench_data in results.get("benchmarks", {}).items():
            metrics = bench_data.get("metrics", {}) if isinstance(bench_data, dict) else {}
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    flat_metrics[f"{prefix}/{bench_name}/{k}"] = v

        if flat_metrics:
            wandb.log(flat_metrics)
            wandb.summary.update(flat_metrics)
            logger.info("W&B: logged %d benchmark metrics.", len(flat_metrics))
    except Exception as e:
        logger.debug("W&B benchmark log failed: %s", e)


def log_data_stats(stats: Dict[str, Any]) -> None:
    """Log data preparation statistics to W&B.

    Args:
        stats: Data stats dict from prepare_data.py.
    """
    try:
        import wandb
        if wandb.run:
            wandb.config.update({"data": stats}, allow_val_change=True)
            logger.info("W&B: data stats logged.")
    except Exception as e:
        logger.debug("W&B data stats log failed: %s", e)


def finish_run() -> None:
    """Finish the current W&B run gracefully."""
    try:
        import wandb
        if wandb.run:
            wandb.finish()
            logger.info("W&B run finished.")
    except Exception as e:
        logger.debug("W&B finish failed: %s", e)
