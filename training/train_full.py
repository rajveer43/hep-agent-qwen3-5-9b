"""
train_full.py — Full fine-tuning of Qwen3.5-9B (or any model) on HEP data.

Primary path: Unsloth FastLanguageModel (2-5× faster, ROCm-compatible build).
Fallback: HF Transformers + Accelerate if Unsloth import fails.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from training.callbacks import (
    GradientNormCallback,
    LossSpikeCallback,
    MemoryProfilingCallback,
    NaNInfDetectionCallback,
)
from training.utils import (
    estimate_training_time,
    get_latest_checkpoint,
    get_run_id,
    load_config,
    log_memory_usage,
    save_training_state,
    set_seed,
    setup_logging,
    verify_tokenizer_roundtrip,
)

load_dotenv()
logger = logging.getLogger(__name__)

UNSLOTH_AVAILABLE = False
try:
    from unsloth import FastLanguageModel
    from unsloth import is_bfloat16_supported
    UNSLOTH_AVAILABLE = True
    logger.info("Unsloth detected — using FastLanguageModel path.")
except ImportError:
    logger.warning(
        "Unsloth not available. Falling back to HF Transformers + Accelerate. "
        "Training will be ~2-5× slower. Set USE_UNSLOTH=0 to suppress this warning."
    )


def load_model_and_tokenizer_unsloth(
    model_name: str,
    config: Dict[str, Any],
) -> tuple:
    """Load model and tokenizer via Unsloth FastLanguageModel.

    Args:
        model_name: HuggingFace model ID.
        config: Training config dict.

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info("Loading model via Unsloth: %s", model_name)
    model_cfg = config.get("model", {})
    unsloth_cfg = config.get("unsloth", {})

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=model_cfg.get("sequence_length", 2048),
        dtype=torch.bfloat16,
        load_in_4bit=False,
        full_finetuning=unsloth_cfg.get("full_finetuning", True),
        token=os.getenv("HF_TOKEN"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=0,
        target_modules=[],
        lora_alpha=0,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing=unsloth_cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state=unsloth_cfg.get("random_state", 42),
        use_rslora=False,
        loftq_config=None,
    ) if not unsloth_cfg.get("full_finetuning", True) else model

    logger.info("Unsloth model loaded. Parameters: %s", f"{sum(p.numel() for p in model.parameters())/1e9:.2f}B")
    return model, tokenizer


def load_model_and_tokenizer_hf(
    model_name: str,
    config: Dict[str, Any],
) -> tuple:
    """Load model and tokenizer via HF Transformers (Unsloth fallback).

    Args:
        model_name: HuggingFace model ID.
        config: Training config dict.

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info("Loading model via HF Transformers: %s", model_name)
    model_cfg = config.get("model", {})
    training_cfg = config.get("training", {})

    attn_impl = model_cfg.get("attn_implementation", "flash_attention_2")
    if not int(os.getenv("USE_FLASH_ATTN", "1")):
        attn_impl = "eager"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            trust_remote_code=model_cfg.get("trust_remote_code", True),
            token=os.getenv("HF_TOKEN"),
        )
    except Exception as e:
        if "flash_attention_2" in str(e):
            logger.warning("Flash Attention 2 failed (%s). Retrying with eager attention.", e)
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
                trust_remote_code=model_cfg.get("trust_remote_code", True),
                token=os.getenv("HF_TOKEN"),
            )
        else:
            raise

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        token=os.getenv("HF_TOKEN"),
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if training_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": training_cfg.get("gradient_checkpointing_use_reentrant", False)
            }
        )
        model.config.use_cache = False

    logger.info(
        "HF model loaded. Parameters: %sB (attn=%s)",
        f"{sum(p.numel() for p in model.parameters())/1e9:.2f}",
        attn_impl,
    )
    return model, tokenizer


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: Any,
    max_length: int,
    text_field: str = "text",
) -> Dataset:
    """Tokenize dataset with proper padding and truncation.

    Args:
        dataset: HF Dataset with text examples.
        tokenizer: HF tokenizer.
        max_length: Maximum sequence length.
        text_field: Name of the text column in the dataset.

    Returns:
        Tokenized HF Dataset.
    """
    def tokenize_fn(examples: Dict[str, Any]) -> Dict[str, Any]:
        result = tokenizer(
            examples[text_field],
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors=None,
        )
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
        num_proc=min(4, os.cpu_count() or 1),
    )
    tokenized = tokenized.filter(
        lambda x: len(x["input_ids"]) > 5,
        desc="Filtering empty",
    )
    return tokenized


def build_training_args(config: Dict[str, Any], output_dir: Path) -> TrainingArguments:
    """Build HF TrainingArguments from config dict.

    Args:
        config: Training config dict (from training_config.yaml).
        output_dir: Directory for checkpoints and logs.

    Returns:
        TrainingArguments object.
    """
    t = config.get("training", {})
    run_name = t.get("run_name", "hep-agent-full-ft")

    # Check optimizer availability
    optim = t.get("optim", "adamw_8bit")
    if optim == "adamw_8bit":
        try:
            import bitsandbytes
        except ImportError:
            logger.warning("bitsandbytes not available; falling back to adamw_torch_fused.")
            optim = "adamw_torch_fused"

    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=t.get("num_train_epochs", 3),
        per_device_train_batch_size=t.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=t.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 8),
        learning_rate=t.get("learning_rate", 5e-6),
        weight_decay=t.get("weight_decay", 0.01),
        warmup_ratio=t.get("warmup_ratio", 0.10),
        max_grad_norm=t.get("max_grad_norm", 1.0),
        lr_scheduler_type=t.get("lr_scheduler_type", "cosine"),
        optim=optim,
        adam_beta1=t.get("adam_beta1", 0.9),
        adam_beta2=t.get("adam_beta2", 0.999),
        adam_epsilon=t.get("adam_epsilon", 1e-8),
        bf16=t.get("bf16", True),
        fp16=t.get("fp16", False),
        tf32=t.get("tf32", True),
        gradient_checkpointing=t.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={
            "use_reentrant": t.get("gradient_checkpointing_use_reentrant", False)
        },
        dataloader_num_workers=t.get("dataloader_num_workers", 4),
        dataloader_pin_memory=t.get("dataloader_pin_memory", False),
        save_strategy=t.get("save_strategy", "steps"),
        save_steps=t.get("save_steps", 500),
        save_total_limit=t.get("save_total_limit", 5),
        load_best_model_at_end=t.get("load_best_model_at_end", True),
        metric_for_best_model=t.get("metric_for_best_model", "eval_loss"),
        greater_is_better=t.get("greater_is_better", False),
        eval_strategy=t.get("eval_strategy", "steps"),
        eval_steps=t.get("eval_steps", 250),
        eval_accumulation_steps=t.get("eval_accumulation_steps", 8),
        logging_strategy=t.get("logging_strategy", "steps"),
        logging_steps=t.get("logging_steps", 10),
        logging_dir=t.get("logging_dir", "./logs/tensorboard"),
        report_to=t.get("report_to", ["wandb", "tensorboard"]),
        run_name=run_name,
        seed=t.get("seed", 42),
        data_seed=t.get("data_seed", 42),
        remove_unused_columns=t.get("remove_unused_columns", False),
        ddp_find_unused_parameters=False,
    )


def main(args: argparse.Namespace) -> None:
    """Main training entry point."""
    run_id = get_run_id("full_ft")
    log_dir = Path(args.log_dir)
    setup_logging(run_id, log_dir)
    logger.info("=== Full Fine-Tuning Run: %s ===", run_id)

    # Load config
    config_path = Path(args.config) if args.config else Path("config/training_config.yaml")
    config = load_config(config_path)

    # Override config with CLI args
    model_name = args.base_model or config["model"]["base_model"]
    config["model"]["base_model"] = model_name

    # Seed
    set_seed(config.get("training", {}).get("seed", 42))

    # Initialize W&B
    if "wandb" in config.get("training", {}).get("report_to", []):
        try:
            import wandb
            wandb.init(
                project="hep-agent-mi300x",
                name=run_id,
                config=config,
                tags=["full-ft", "hep", "qwen3.5-9b"],
            )
            logger.info("W&B initialized: %s", wandb.run.url if wandb.run else "N/A")
        except Exception as e:
            logger.warning("W&B init failed: %s. Continuing without W&B.", e)

    # Load model
    use_unsloth = UNSLOTH_AVAILABLE and int(os.getenv("USE_UNSLOTH", "1"))
    t0 = time.time()
    if use_unsloth:
        try:
            model, tokenizer = load_model_and_tokenizer_unsloth(model_name, config)
        except Exception as e:
            logger.warning("Unsloth load failed (%s). Falling back to HF.", e)
            model, tokenizer = load_model_and_tokenizer_hf(model_name, config)
    else:
        model, tokenizer = load_model_and_tokenizer_hf(model_name, config)

    logger.info("Model loaded in %.1fs", time.time() - t0)
    log_memory_usage("after_model_load")

    # Tokenizer round-trip test
    verify_tokenizer_roundtrip(tokenizer)

    # Log model architecture summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model: %s | Total params: %.2fB | Trainable: %.2fB (%.1f%%)",
        model_name,
        total_params / 1e9,
        trainable_params / 1e9,
        100.0 * trainable_params / total_params,
    )

    # Load and tokenize datasets
    max_length = config.get("model", {}).get("sequence_length", 2048)
    data_cfg = config.get("data", {})

    train_data_path = args.train_file or data_cfg.get("train_file", "./data/processed/train.jsonl")
    val_data_path = args.val_file or data_cfg.get("val_file", "./data/processed/val.jsonl")

    logger.info("Loading datasets: train=%s val=%s", train_data_path, val_data_path)
    raw_train = load_dataset("json", data_files=train_data_path, split="train")
    raw_val = load_dataset("json", data_files=val_data_path, split="train")

    logger.info("Tokenizing datasets...")
    train_dataset = tokenize_dataset(raw_train, tokenizer, max_length)
    val_dataset = tokenize_dataset(raw_val, tokenizer, max_length)

    logger.info("Dataset sizes: train=%d  val=%d", len(train_dataset), len(val_dataset))

    # Estimate training time
    time_est = estimate_training_time(
        num_examples=len(train_dataset),
        num_epochs=config.get("training", {}).get("num_train_epochs", 3),
        batch_size=config.get("training", {}).get("per_device_train_batch_size", 4),
        grad_accum=config.get("training", {}).get("gradient_accumulation_steps", 8),
        sequence_length=max_length,
    )
    logger.info(
        "Estimated training: %.1f hours (%d steps, %.2fB tokens)",
        time_est["total_hours"],
        time_est["total_steps"],
        time_est["total_tokens_B"],
    )

    # Build training arguments
    output_dir = Path(args.output_dir) if args.output_dir else Path(
        config.get("training", {}).get("output_dir", "./checkpoints")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = build_training_args(config, output_dir)

    # Profiling config
    profiling_cfg = config.get("profiling", {})
    stability_cfg = config.get("stability", {})

    # Build callbacks
    callbacks: list = [
        NaNInfDetectionCallback(
            max_skipped=stability_cfg.get("max_skipped_batches", 50),
        ),
        LossSpikeCallback(
            spike_multiplier=stability_cfg.get("loss_spike_multiplier", 3.0),
            window_size=stability_cfg.get("rolling_mean_window", 20),
        ),
        GradientNormCallback(log_every_n_steps=50),
    ]
    if profiling_cfg.get("enabled", True):
        callbacks.append(
            MemoryProfilingCallback(
                snapshot_every_n_steps=profiling_cfg.get("snapshot_every_n_steps", 500),
                profile_dir=Path(profiling_cfg.get("profile_dir", "./logs/memory_profiles")),
            )
        )

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    # Auto-resume from checkpoint
    resume_checkpoint = None
    if not args.no_resume:
        resume_checkpoint = get_latest_checkpoint(output_dir)
        if resume_checkpoint:
            logger.info("Resuming from checkpoint: %s", resume_checkpoint)

    # Pre-training sanity checks
    logger.info("Running pre-training sanity checks...")
    model.eval()
    with torch.no_grad():
        sample = train_dataset[0]
        input_ids = torch.tensor([sample["input_ids"][:64]], device=model.device if hasattr(model, 'device') else "cuda")
        try:
            out = model(input_ids=input_ids, labels=input_ids)
            logger.info("Forward pass test: loss=%.4f ✓", out.loss.item())
        except Exception as e:
            raise RuntimeError(f"Pre-training forward pass failed: {e}") from e
    model.train()
    log_memory_usage("after_sanity_check")

    # Save pipeline state
    save_training_state(
        {
            "run_id": run_id,
            "stage": "training_started",
            "model": model_name,
            "train_size": len(train_dataset),
            "val_size": len(val_dataset),
            "estimated_hours": time_est["total_hours"],
        },
        Path("."),
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    # Train
    logger.info("Starting training...")
    t_train_start = time.time()
    train_result = trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    train_elapsed = time.time() - t_train_start

    logger.info(
        "Training complete in %.2f hours. Metrics: %s",
        train_elapsed / 3600,
        train_result.metrics,
    )

    # Save final model
    logger.info("Saving final model to %s...", output_dir / "final")
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))

    # Log final memory
    log_memory_usage("training_complete")

    # Save metrics
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    save_training_state(
        {
            "run_id": run_id,
            "stage": "training_complete",
            "model": model_name,
            "train_metrics": train_result.metrics,
            "elapsed_hours": round(train_elapsed / 3600, 2),
            "final_model_path": str(output_dir / "final"),
        },
        Path("."),
    )

    logger.info("=== Training complete. Model saved to: %s ===", output_dir / "final")

    try:
        import wandb
        if wandb.run:
            wandb.finish()
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Full fine-tuning of LLM on HEP data (Unsloth or HF Transformers).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-model", default=None, help="Base model HF ID. Overrides config.")
    parser.add_argument("--config", default=None, help="Path to training_config.yaml.")
    parser.add_argument("--train-file", default=None, help="Path to train.jsonl.")
    parser.add_argument("--val-file", default=None, help="Path to val.jsonl.")
    parser.add_argument("--output-dir", default=None, help="Checkpoint output directory.")
    parser.add_argument("--log-dir", default="./logs", help="Log file directory.")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh (ignore checkpoints).")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    main(args)
