"""
exact_match.py — Exact match metrics with normalization for physics text.
"""

from __future__ import annotations

import re
import string
from typing import List, Optional


def normalize_answer(text: str) -> str:
    """Normalize answer text for comparison.

    Lowercases, removes punctuation and extra whitespace, and
    normalizes numeric representations.

    Args:
        text: Raw answer string.

    Returns:
        Normalized answer string.
    """
    text = text.lower().strip()
    text = re.sub(r"[^\w\s.%+-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match_score(
    predictions: List[str],
    references: List[str],
    normalize: bool = True,
) -> float:
    """Compute exact match accuracy between lists of predictions and references.

    Args:
        predictions: List of model-generated answer strings.
        references: List of ground-truth answer strings.
        normalize: Whether to normalize before comparison.

    Returns:
        Fraction of exact matches (0.0 to 1.0).

    Raises:
        ValueError: If input lists have different lengths.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: predictions={len(predictions)}, references={len(references)}"
        )
    if not predictions:
        return 0.0

    matches = 0
    for pred, ref in zip(predictions, references):
        p = normalize_answer(pred) if normalize else pred.strip()
        r = normalize_answer(ref) if normalize else ref.strip()
        if p == r:
            matches += 1

    return matches / len(predictions)


def multiple_choice_score(
    predictions: List[str],
    references: List[str],
    choices: Optional[List[List[str]]] = None,
) -> float:
    """Compute accuracy for multiple-choice questions.

    Extracts the chosen option letter (A/B/C/D) from model response
    and compares to reference.

    Args:
        predictions: List of model responses (may include reasoning).
        references: List of correct answer letters (e.g., 'A', 'B', 'C', 'D').
        choices: Optional list of choices lists (not used directly, for context).

    Returns:
        Accuracy score (0.0-1.0).
    """
    if not predictions:
        return 0.0

    correct = 0
    for pred, ref in zip(predictions, references):
        extracted = _extract_choice(pred)
        if extracted and extracted.upper() == ref.strip().upper():
            correct += 1

    return correct / len(predictions)


def _extract_choice(text: str) -> Optional[str]:
    """Extract the chosen letter from a multiple-choice response.

    Tries several patterns: 'The answer is A', 'Answer: B', standalone 'C', etc.

    Args:
        text: Model response text.

    Returns:
        Extracted choice letter or None.
    """
    patterns = [
        r"(?:the\s+)?(?:correct\s+)?answer\s+is\s+\(?([A-Da-d])\)?",
        r"(?:I\s+choose|select|pick)\s+\(?([A-Da-d])\)?",
        r"^([A-Da-d])[.):\s]",
        r"\b([A-Da-d])\s+is\s+correct",
        r"\(([A-Da-d])\)",
    ]
    text_lower = text.lower().strip()
    for pattern in patterns:
        m = re.search(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1).upper()
    # Last resort: first capital letter A-D
    m = re.search(r"\b([A-D])\b", text)
    if m:
        return m.group(1)
    return None
