"""
physics_qa.py — Custom HEP Q&A benchmark on the held-out test set.
Evaluates exact match, ROUGE-L, and optionally LLM judge scores.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def _load_model(model_path: str) -> tuple:
    """Load model and tokenizer for inference.

    Args:
        model_path: HuggingFace model path or local directory.

    Returns:
        Tuple of (model, tokenizer).
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        token=os.getenv("HF_TOKEN"),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        token=os.getenv("HF_TOKEN"),
    )
    model.eval()
    return model, tokenizer


def _generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 512,
) -> str:
    """Generate a response for a given prompt.

    Args:
        model: Language model.
        tokenizer: Tokenizer.
        prompt: Input prompt string.
        max_new_tokens: Maximum tokens to generate.

    Returns:
        Generated text (response only, not including prompt).
    """
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1536,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    response_ids = outputs[0][prompt_len:]
    return tokenizer.decode(response_ids, skip_special_tokens=True).strip()


def _compute_rouge_l(reference: str, hypothesis: str) -> float:
    """Compute ROUGE-L F1 score.

    Args:
        reference: Reference text.
        hypothesis: Generated text.

    Returns:
        ROUGE-L F1 score (0-1).
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return scores["rougeL"].fmeasure
    except Exception:
        words_ref = set(reference.lower().split())
        words_hyp = set(hypothesis.lower().split())
        if not words_ref or not words_hyp:
            return 0.0
        intersection = len(words_ref & words_hyp)
        return 2.0 * intersection / (len(words_ref) + len(words_hyp))


def run(model_path: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """Run HEP-QA benchmark on held-out test set.

    Args:
        model_path: Path to the model to evaluate.
        config: Evaluation config dict containing 'benchmark_config.data_path' etc.

    Returns:
        Results dict with aggregate and per-example scores.
    """
    bench_cfg = config.get("benchmark_config", {})
    data_path = bench_cfg.get("data_path", "./data/processed/test.jsonl")
    max_examples = bench_cfg.get("num_examples", 1000)
    max_new_tokens = 512

    logger.info("HEP-QA: loading test data from %s (max %d examples)", data_path, max_examples)

    examples = []
    with open(data_path) as f:
        for i, line in enumerate(f):
            if i >= max_examples:
                break
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not examples:
        logger.error("No examples loaded from %s", data_path)
        return {"error": "No test examples found"}

    logger.info("HEP-QA: evaluating %d examples on model %s", len(examples), model_path)
    model, tokenizer = _load_model(model_path)

    # Detect format from model name
    if "gemma" in model_path.lower():
        from data.formatters.gemma_format import GemmaFormatter
        formatter = GemmaFormatter()
        get_prompt = formatter.get_prompt_only
    else:
        from data.formatters.chatml_format import ChatMLFormatter
        formatter = ChatMLFormatter()
        get_prompt = formatter.get_prompt_only

    results_per_example = []
    rouge_scores = []
    exact_matches = 0

    for ex in tqdm(examples, desc="HEP-QA inference"):
        prompt = get_prompt(ex.get("question", ""))
        reference = ex.get("answer", "")
        generated = _generate_response(model, tokenizer, prompt, max_new_tokens)

        rouge_l = _compute_rouge_l(reference, generated)
        is_exact = generated.strip().lower() == reference.strip().lower()

        rouge_scores.append(rouge_l)
        if is_exact:
            exact_matches += 1

        results_per_example.append(
            {
                "id": ex.get("id", ""),
                "question": ex.get("question", "")[:200],
                "reference": reference[:500],
                "generated": generated[:500],
                "rouge_l": rouge_l,
                "exact_match": is_exact,
                "topic": ex.get("topic", ""),
            }
        )

    n = len(examples)
    avg_rouge_l = sum(rouge_scores) / n if n > 0 else 0.0
    exact_match_rate = exact_matches / n if n > 0 else 0.0

    # Per-topic breakdown
    topic_scores: Dict[str, List[float]] = {}
    for r in results_per_example:
        t = r.get("topic", "other")
        topic_scores.setdefault(t, []).append(r["rouge_l"])
    topic_avg = {t: sum(v) / len(v) for t, v in topic_scores.items() if v}

    results = {
        "benchmark": "hep_qa",
        "model": model_path,
        "num_examples": n,
        "metrics": {
            "rouge_l": round(avg_rouge_l, 4),
            "exact_match": round(exact_match_rate, 4),
        },
        "per_topic": topic_avg,
        "examples": results_per_example[:50],  # Save first 50 for inspection
    }

    logger.info(
        "HEP-QA results: ROUGE-L=%.4f  ExactMatch=%.4f  n=%d",
        avg_rouge_l,
        exact_match_rate,
        n,
    )
    return results
