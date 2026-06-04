"""
train_qlora.py — QLoRA fallback training for large models (27B+) that don't fit
full fine-tuning on MI300X. Uses 4-bit NF4 quantization + LoRA r64 alpha128.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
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
from training.train_full import build_training_args, tokenize_dataset

load_dotenv()
logger = logging.getLogger(__name__)


def load_qlora_model(model_name: str, config: Dict[str, Any]) -> tuple:
    """Load model in 4-bit NF4 quantization for QLoRA training.

    Args:
        model_name: HuggingFace model ID.
        config: Training config dict.

    Returns:
        Tuple of (peft_model, tokenizer).
    """
    qlora_cfg = config.get("qlora", {})
    model_cfg = config.get("model", {})

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=qlora_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=qlora_cfg.get("bnb_4bit_use_double_quant", True),
    )

    logger.info("Loading model in 4-bit NF4: %s", model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        token=os.getenv("HF_TOKEN"),
        attn_implementation="eager",  # Flash attn + 4-bit can be unstable
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_config = LoraConfig(
        r=qlora_cfg.get("lora_r", 64),
        lora_alpha=qlora_cfg.get("lora_alpha", 128),
        lora_dropout=qlora_cfg.get("lora_dropout", 0.05),
        bias=qlora_cfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
        target_modules=qlora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        token=os.getenv("HF_TOKEN"),
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "QLoRA model: total=%.2fB  trainable=%.2fB (%.2f%%)  "
        "r=%d  alpha=%d",
        total_params / 1e9,
        trainable_params / 1e9,
        100.0 * trainable_params / total_params,
        lora_cfg.r if hasattr(lora_config, 'r') else qlora_cfg.get("lora_r", 64),
        lora_cfg.lora_alpha if hasattr(lora_config, 'lora_alpha') else qlora_cfg.get("lora_alpha", 128),
    )

    return model, tokenizer


def main(args: argparse.Namespace) -> None:
    """Main QLoRA training entry point."""
    run_id = get_run_id("qlora")
    setup_logging(run_id, Path(args.log_dir))
    logger.info("=== QLoRA Training Run: %s ===", run_id)

    config_path = Path(args.config) if args.config else Path("config/training_config.yaml")
    config = load_config(config_path)

    model_name = args.base_model or config["model"]["base_model"]
    set_seed(config.get("training", {}).get("seed", 42))

    try:
        import wandb
        wandb.init(
            project="hep-agent-mi300x",
            name=run_id,
            config=config,
            tags=["qlora", "hep", model_name.split("/")[-1].lower()],
        )
    except Exception as e:
        logger.warning("W&B init failed: %s", e)

    model, tokenizer = load_qlora_model(model_name, config)
    log_memory_usage("after_model_load")
    verify_tokenizer_roundtrip(tokenizer)

    max_length = config.get("model", {}).get("sequence_length", 2048)
    data_cfg = config.get("data", {})
    train_data_path = args.train_file or data_cfg.get("train_file", "./data/processed/train.jsonl")
    val_data_path = args.val_file or data_cfg.get("val_file", "./data/processed/val.jsonl")

    raw_train = load_dataset("json", data_files=train_data_path, split="train")
    raw_val = load_dataset("json", data_files=val_data_path, split="train")
    train_dataset = tokenize_dataset(raw_train, tokenizer, max_length)
    val_dataset = tokenize_dataset(raw_val, tokenizer, max_length)

    logger.info("Datasets: train=%d  val=%d", len(train_dataset), len(val_dataset))

    output_dir = Path(args.output_dir) if args.output_dir else Path("./checkpoints_qlora")
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = build_training_args(config, output_dir)

    stability_cfg = config.get("stability", {})
    callbacks = [
        NaNInfDetectionCallback(max_skipped=stability_cfg.get("max_skipped_batches", 50)),
        LossSpikeCallback(
            spike_multiplier=stability_cfg.get("loss_spike_multiplier", 3.0),
            window_size=stability_cfg.get("rolling_mean_window", 20),
        ),
        GradientNormCallback(log_every_n_steps=50),
        MemoryProfilingCallback(snapshot_every_n_steps=500),
    ]

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    resume_checkpoint = None if args.no_resume else get_latest_checkpoint(output_dir)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    logger.info("Starting QLoRA training...")
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    elapsed = time.time() - t0

    logger.info("QLoRA training complete in %.2f hours.", elapsed / 3600)

    # Merge LoRA weights into base model for full-weight save
    logger.info("Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload()
    merged_output = output_dir / "merged_final"
    merged_model.save_pretrained(str(merged_output), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_output))
    logger.info("Merged model saved to: %s", merged_output)

    save_training_state(
        {
            "run_id": run_id,
            "stage": "qlora_training_complete",
            "model": model_name,
            "elapsed_hours": round(elapsed / 3600, 2),
            "merged_model_path": str(merged_output),
        },
        Path("."),
    )

    try:
        import wandb
        if wandb.run:
            wandb.finish()
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tuning for large models (27B+).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--log-dir", default="./logs")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    main(args)
