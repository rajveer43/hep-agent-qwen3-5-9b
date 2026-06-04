"""
llm_judge.py — LLM-based evaluation judge using GPT-4o or Claude API.
Scores open-ended HEP answers on factual accuracy, physics rigor,
reasoning quality, and clarity. Caches results by content hash.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """You are an expert physics professor evaluating student answers to high energy physics questions.
Score the answer on these four dimensions, each on a 1-5 integer scale:

1. **factual_accuracy** (1-5): Are the physics facts, values, and equations correct?
   1=Major errors, 3=Mostly correct with minor issues, 5=Completely accurate

2. **physics_rigor** (1-5): Is proper physics formalism used (units, equations, notation)?
   1=Informal/wrong formalism, 3=Adequate formalism, 5=Excellent rigorous treatment

3. **reasoning_quality** (1-5): Is the logical flow clear and the explanation complete?
   1=Confusing/incomplete, 3=Adequate reasoning, 5=Exceptionally clear and thorough

4. **clarity** (1-5): Is the answer clearly written for a physics audience?
   1=Unclear, 3=Adequately clear, 5=Exceptionally clear

Respond ONLY with valid JSON in this exact format:
{
  "factual_accuracy": <1-5>,
  "physics_rigor": <1-5>,
  "reasoning_quality": <1-5>,
  "clarity": <1-5>,
  "brief_comment": "<one sentence explaining main strengths/issues>"
}"""

SCORING_WEIGHTS = {
    "factual_accuracy": 0.35,
    "physics_rigor": 0.30,
    "reasoning_quality": 0.25,
    "clarity": 0.10,
}


def _hash_content(question: str, response: str) -> str:
    """Compute a cache key from question + response.

    Args:
        question: The question text.
        response: The model response text.

    Returns:
        Hex digest string.
    """
    return hashlib.sha256(f"{question}|||{response}".encode()).hexdigest()[:16]


def _call_openai(
    question: str,
    response: str,
    model: str = "gpt-4o",
) -> Optional[Dict[str, Any]]:
    """Call OpenAI API for judgment.

    Args:
        question: Physics question.
        response: Model response to evaluate.
        model: OpenAI model name.

    Returns:
        Parsed scores dict or None on failure.
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        user_msg = f"Question: {question}\n\nAnswer to evaluate:\n{response}"
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        return json.loads(completion.choices[0].message.content)
    except Exception as e:
        logger.debug("OpenAI judge call failed: %s", e)
        return None


def _call_anthropic(
    question: str,
    response: str,
    model: str = "claude-opus-4-7",
) -> Optional[Dict[str, Any]]:
    """Call Anthropic Claude API for judgment.

    Args:
        question: Physics question.
        response: Model response to evaluate.
        model: Claude model name.

    Returns:
        Parsed scores dict or None on failure.
    """
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        user_msg = f"Question: {question}\n\nAnswer to evaluate:\n{response}"
        message = client.messages.create(
            model=model,
            max_tokens=200,
            system=JUDGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
            temperature=0.0,
        )
        content = message.content[0].text
        # Extract JSON from response
        start = content.find("{")
        end = content.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(content[start:end])
        return None
    except Exception as e:
        logger.debug("Anthropic judge call failed: %s", e)
        return None


def _compute_weighted_score(scores: Dict[str, Any]) -> float:
    """Compute weighted composite score from dimension scores.

    Args:
        scores: Dict with keys for each scoring dimension.

    Returns:
        Weighted average score (1-5 scale).
    """
    total = 0.0
    for dim, weight in SCORING_WEIGHTS.items():
        val = scores.get(dim, 3)
        total += val * weight
    return round(total, 3)


class LLMJudge:
    """LLM-based judge for evaluating HEP model responses.

    Args:
        provider: API provider — 'anthropic' or 'openai'.
        model: Model name (defaults to provider's best model).
        cache_dir: Directory for caching judgments.
        max_examples: Maximum examples to judge (cost control).
    """

    def __init__(
        self,
        provider: str = "anthropic",
        model: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        max_examples: int = 500,
    ) -> None:
        self.provider = provider.lower()
        self.model = model or (
            "claude-opus-4-7" if self.provider == "anthropic" else "gpt-4o"
        )
        self.cache_dir = Path(cache_dir) if cache_dir else Path("./evaluation/judge_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_examples = max_examples
        self._cache: Dict[str, Dict] = self._load_cache()
        self._api_calls = 0
        self._cache_hits = 0

    def _load_cache(self) -> Dict[str, Dict]:
        """Load existing judgment cache."""
        cache_path = self.cache_dir / "judgments.json"
        if cache_path.exists():
            with open(cache_path) as f:
                cache = json.load(f)
            logger.info("Loaded %d cached judgments from %s", len(cache), cache_path)
            return cache
        return {}

    def _save_cache(self) -> None:
        """Persist judgment cache to disk."""
        cache_path = self.cache_dir / "judgments.json"
        with open(cache_path, "w") as f:
            json.dump(self._cache, f, indent=2)

    def _judge_single(self, question: str, response: str) -> Optional[Dict[str, Any]]:
        """Judge a single Q&A pair, using cache if available.

        Args:
            question: Physics question.
            response: Model response.

        Returns:
            Scores dict or None on failure.
        """
        cache_key = _hash_content(question, response)

        if cache_key in self._cache:
            self._cache_hits += 1
            return self._cache[cache_key]

        # Rate limiting: 0.5s between calls
        time.sleep(0.5)
        self._api_calls += 1

        if self.provider == "anthropic":
            scores = _call_anthropic(question, response, self.model)
        else:
            scores = _call_openai(question, response, self.model)

        if scores:
            scores["weighted_score"] = _compute_weighted_score(scores)
            scores["cache_key"] = cache_key
            self._cache[cache_key] = scores
            if self._api_calls % 10 == 0:
                self._save_cache()

        return scores

    def judge_batch(
        self,
        examples: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Judge a batch of question-response pairs.

        Args:
            examples: List of dicts with 'question' and 'generated' keys.

        Returns:
            Dict with aggregate and per-example scores.
        """
        limited = examples[: self.max_examples]
        logger.info(
            "LLM Judge: evaluating %d/%d examples (provider=%s model=%s)",
            len(limited),
            len(examples),
            self.provider,
            self.model,
        )

        all_scores = []
        failed = 0

        for ex in limited:
            question = ex.get("question", "")
            response = ex.get("generated", ex.get("response", ""))
            if not question or not response:
                continue

            scores = self._judge_single(question, response)
            if scores:
                all_scores.append(scores)
            else:
                failed += 1

        self._save_cache()

        if not all_scores:
            return {"error": "No successful judgments", "failed": failed}

        # Aggregate
        agg = {}
        for dim in list(SCORING_WEIGHTS.keys()) + ["weighted_score"]:
            vals = [s[dim] for s in all_scores if isinstance(s.get(dim), (int, float))]
            agg[f"avg_{dim}"] = round(sum(vals) / len(vals), 3) if vals else 0.0

        logger.info(
            "LLM Judge: weighted_score=%.3f  api_calls=%d  cache_hits=%d  failed=%d",
            agg.get("avg_weighted_score", 0),
            self._api_calls,
            self._cache_hits,
            failed,
        )

        return {
            "provider": self.provider,
            "model": self.model,
            "num_judged": len(all_scores),
            "num_failed": failed,
            "api_calls": self._api_calls,
            "cache_hits": self._cache_hits,
            "aggregate": agg,
            "all_scores": all_scores,
        }
