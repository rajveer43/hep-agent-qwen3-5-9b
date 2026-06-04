"""
hpo_sweep.py — Hyperparameter optimization with Optuna ASHA pruner.

Runs 5 trials × 500 steps each (~2 hours). Saves best config to
logs/hpo_best_params.yaml for use in the main training run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import optuna
import torch
import yaml
from datasets import load_dataset
from dotenv import load_dotenv
from optuna.pruners import SuccessiveHalvingPruner
from optuna.samplers import TPESampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from training.train_full import build_training_args, tokenize_dataset
from training.utils import (
    get_run_id,
    load_config,
    set_seed,
    setup_logging,
)

load_dotenv()
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class OptunaPruningCallback:
    """Optuna pruning callback for HuggingFace Trainer.

    Reports intermediate values to Optuna and raises TrialPruned when needed.

    Args:
        trial: Optuna trial object.
        metric: Metric name to monitor (e.g., 'eval_loss').
    """

    def __init__(self, trial: optuna.Trial, metric: str = "eval_loss") -> None:
        self.trial = trial
        self.metric = metric
        self._step = 0

    def __call__(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        """Called by Trainer at each log step."""
        if not state.log_history:
            return
        last_log = state.log_history[-1]
        val = last_log.get(self.metric)
        if val is None:
            return
        self._step += 1
        self.trial.report(val, self._step)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"Trial pruned at step {self._step} (metric={val:.4f})")


def _load_small_dataset(
    train_path: str,
    val_path: str,
    tokenizer: Any,
    max_length: int,
    max_train_samples: int = 2000,
) -> tuple:
    """Load a small subset for HPO trials (faster iteration).

    Args:
        train_path: Path to train.jsonl.
        val_path: Path to val.jsonl.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length.
        max_train_samples: Maximum samples for HPO (subset for speed).

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    raw_train = load_dataset("json", data_files=train_path, split="train")
    raw_val = load_dataset("json", data_files=val_path, split="train")

    # Subsample for speed
    if len(raw_train) > max_train_samples:
        raw_train = raw_train.select(range(max_train_samples))
    max_val = min(500, len(raw_val))
    raw_val = raw_val.select(range(max_val))

    train_ds = tokenize_dataset(raw_train, tokenizer, max_length)
    val_ds = tokenize_dataset(raw_val, tokenizer, max_length)
    return train_ds, val_ds


def objective(
    trial: optuna.Trial,
    base_config: Dict[str, Any],
    hpo_config: Dict[str, Any],
    train_dataset: Any,
    val_dataset: Any,
    tokenizer: Any,
    model_name: str,
    output_base: Path,
) -> float:
    """Optuna objective function for one HPO trial.

    Args:
        trial: Optuna trial object.
        base_config: Base training config.
        hpo_config: HPO-specific config with search space.
        train_dataset: Pre-tokenized training dataset.
        val_dataset: Pre-tokenized validation dataset.
        tokenizer: HuggingFace tokenizer.
        model_name: Base model identifier.
        output_base: Directory for trial checkpoints.

    Returns:
        Best eval_loss achieved by this trial.
    """
    ss = hpo_config.get("search_space", {})
    fixed = hpo_config.get("fixed_params", {})

    # Sample hyperparameters
    lr = trial.suggest_float(
        "learning_rate",
        ss.get("learning_rate", {}).get("low", 1e-6),
        ss.get("learning_rate", {}).get("high", 1e-4),
        log=True,
    )
    warmup_ratio = trial.suggest_float(
        "warmup_ratio",
        ss.get("warmup_ratio", {}).get("low", 0.03),
        ss.get("warmup_ratio", {}).get("high", 0.15),
    )
    weight_decay = trial.suggest_float(
        "weight_decay",
        ss.get("weight_decay", {}).get("low", 0.0),
        ss.get("weight_decay", {}).get("high", 0.1),
    )
    batch_size = trial.suggest_categorical(
        "per_device_train_batch_size",
        ss.get("per_device_train_batch_size", {}).get("choices", [2, 4, 8]),
    )
    grad_accum = trial.suggest_categorical(
        "gradient_accumulation_steps",
        ss.get("gradient_accumulation_steps", {}).get("choices", [4, 8, 16]),
    )
    scheduler = trial.suggest_categorical(
        "lr_scheduler_type",
        ss.get("lr_scheduler_type", {}).get("choices", ["cosine", "linear"]),
    )

    trial_dir = output_base / f"trial_{trial.number}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    # Build trial config
    trial_config = {
        "training": {
            **base_config.get("training", {}),
            "learning_rate": lr,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "lr_scheduler_type": scheduler,
            "num_train_epochs": 1,
            "max_steps": fixed.get("max_steps", 500),
            "eval_steps": fixed.get("eval_steps", 50),
            "save_steps": 99999,  # Don't save intermediate checkpoints
            "save_total_limit": 1,
            "load_best_model_at_end": False,
            "logging_steps": 10,
            "report_to": [],  # No W&B during HPO trials
        }
    }

    # Load fresh model for each trial
    logger.info("Trial %d: lr=%.2e  warmup=%.2f  wd=%.3f  bs=%d  ga=%d  sched=%s",
                trial.number, lr, warmup_ratio, weight_decay, batch_size, grad_accum, scheduler)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            use_cache=False,
            trust_remote_code=True,
            token=os.getenv("HF_TOKEN"),
        )
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except Exception as e:
        logger.error("Trial %d model load failed: %s", trial.number, e)
        raise optuna.TrialPruned(f"Model load failed: {e}")

    training_args = build_training_args(trial_config, trial_dir)

    pruning_cb = OptunaPruningCallback(trial, metric="eval_loss")

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    class PruningTrainerCallback:
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics:
                pruning_cb(args, state, control, metrics=metrics)

    from transformers import TrainerCallback as TC
    class _PruningCB(TC):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics:
                return
            val = metrics.get("eval_loss")
            if val is not None:
                trial.report(val, state.global_step)
                if trial.should_prune():
                    control.should_training_stop = True

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[_PruningCB()],
    )

    try:
        result = trainer.train()
        eval_result = trainer.evaluate()
        eval_loss = eval_result.get("eval_loss", float("inf"))
    except optuna.TrialPruned:
        raise
    except Exception as e:
        logger.error("Trial %d training failed: %s", trial.number, e)
        return float("inf")
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("Trial %d complete: eval_loss=%.4f", trial.number, eval_loss)
    return eval_loss


def main(args: argparse.Namespace) -> None:
    """Run HPO sweep and save best config."""
    run_id = get_run_id("hpo")
    setup_logging(run_id, Path(args.log_dir))
    logger.info("=== HPO Sweep: %s ===", run_id)

    config_path = Path(args.config) if args.config else Path("config/training_config.yaml")
    hpo_config_path = Path(args.hpo_config) if args.hpo_config else Path("config/hpo_config.yaml")

    base_config = load_config(config_path)
    hpo_config = load_config(hpo_config_path)

    if args.skip_hpo:
        logger.info("--skip-hpo set. Using default best params.")
        best_params = hpo_config.get("default_best_params", {})
        best_params_path = Path(hpo_config.get("best_params_path", "logs/hpo_best_params.yaml"))
        best_params_path.parent.mkdir(parents=True, exist_ok=True)
        with open(best_params_path, "w") as f:
            yaml.dump(best_params, f)
        logger.info("Default params saved to %s", best_params_path)
        return

    model_name = args.base_model or base_config["model"]["base_model"]
    set_seed(42)

    # Load tokenizer once (reuse across trials)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        token=os.getenv("HF_TOKEN"),
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load small dataset subset for HPO
    data_cfg = base_config.get("data", {})
    train_path = data_cfg.get("train_file", "./data/processed/train.jsonl")
    val_path = data_cfg.get("val_file", "./data/processed/val.jsonl")
    max_length = base_config.get("model", {}).get("sequence_length", 2048)

    logger.info("Preparing HPO dataset subset...")
    train_ds, val_ds = _load_small_dataset(train_path, val_path, tokenizer, max_length)
    logger.info("HPO datasets: train=%d  val=%d", len(train_ds), len(val_ds))

    output_base = Path("./logs/hpo_trials")
    output_base.mkdir(parents=True, exist_ok=True)

    # Create Optuna study
    asha_cfg = hpo_config.get("asha", {})
    pruner = SuccessiveHalvingPruner(
        min_resource=asha_cfg.get("min_resource", 100),
        reduction_factor=asha_cfg.get("reduction_factor", 3),
    )
    sampler = TPESampler(seed=42)

    storage = hpo_config.get("optuna", {}).get(
        "storage", f"sqlite:///logs/hpo_study_{run_id}.db"
    )
    Path("logs").mkdir(exist_ok=True)

    study = optuna.create_study(
        study_name=hpo_config.get("optuna", {}).get("study_name", "hep-agent-hpo"),
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=True,
    )

    n_trials = hpo_config.get("optuna", {}).get("n_trials", 5)
    time_budget = hpo_config.get("time_budget", {}).get("max_total_hours", 2.0) * 3600

    logger.info("Running %d HPO trials (time budget: %.1fh)...", n_trials, time_budget / 3600)
    t_start = time.time()

    study.optimize(
        lambda trial: objective(
            trial,
            base_config,
            hpo_config,
            train_ds,
            val_ds,
            tokenizer,
            model_name,
            output_base,
        ),
        n_trials=n_trials,
        timeout=time_budget,
        catch=(Exception,),
    )

    elapsed = time.time() - t_start
    logger.info("HPO complete in %.1f minutes.", elapsed / 60)

    best_trial = study.best_trial
    logger.info(
        "Best trial #%d: eval_loss=%.4f params=%s",
        best_trial.number,
        best_trial.value,
        best_trial.params,
    )

    # Save results
    results = {
        "run_id": run_id,
        "best_trial": best_trial.number,
        "best_value": best_trial.value,
        "best_params": best_trial.params,
        "all_trials": [
            {"number": t.number, "value": t.value, "params": t.params, "state": str(t.state)}
            for t in study.trials
        ],
    }
    results_path = Path(hpo_config.get("results_path", "logs/hpo_results.json"))
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("HPO results saved to %s", results_path)

    # Save best params as YAML for use in main training
    best_params_path = Path(hpo_config.get("best_params_path", "logs/hpo_best_params.yaml"))
    with open(best_params_path, "w") as f:
        yaml.dump(best_trial.params, f)
    logger.info("Best params saved to %s", best_params_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Optuna ASHA hyperparameter sweep for HEP-Agent.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--hpo-config", default=None)
    parser.add_argument("--log-dir", default="./logs")
    parser.add_argument(
        "--skip-hpo",
        action="store_true",
        help="Skip HPO; write default best params and exit.",
    )
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    main(args)
