"""
data_quality.py — Data quality validation pipeline.
Implements MinHash deduplication, length filtering, language detection, PII removal,
and toxicity filtering for HEP training data.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

from datasketch import MinHash, MinHashLSH
from tqdm import tqdm

logger = logging.getLogger(__name__)

# PII patterns
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

# Toxicity wordlist (minimal; supplement with Detoxify for production)
_TOXIC_TERMS: Set[str] = {
    "fuck", "shit", "asshole", "bitch", "cunt", "nigger", "faggot",
    "retard", "rape", "murder", "kill yourself",
}

# Language detection threshold
_LANG_CONFIDENCE_THRESHOLD = 0.9


def _ngrams(text: str, n: int = 3) -> List[str]:
    """Generate character n-grams from text for MinHash.

    Args:
        text: Input text.
        n: N-gram size.

    Returns:
        List of n-gram strings.
    """
    text = text.lower()
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def _build_minhash(text: str, num_perm: int = 128) -> MinHash:
    """Build MinHash signature for a text.

    Args:
        text: Input text.
        num_perm: Number of hash permutations (higher = more accurate).

    Returns:
        MinHash object.
    """
    m = MinHash(num_perm=num_perm)
    for gram in _ngrams(text, n=3):
        m.update(gram.encode("utf-8"))
    return m


def _is_english(text: str) -> bool:
    """Detect if text is primarily English.

    Uses langdetect as primary; falls back to heuristic on failure.

    Args:
        text: Input text.

    Returns:
        True if text is English.
    """
    try:
        from langdetect import detect, detect_langs
        langs = detect_langs(text[:500])
        for lang_prob in langs:
            if lang_prob.lang == "en" and lang_prob.prob >= _LANG_CONFIDENCE_THRESHOLD:
                return True
        return detect(text[:500]) == "en"
    except Exception:
        # Heuristic: check if most words are ASCII
        words = text.split()
        if not words:
            return False
        ascii_words = sum(1 for w in words if w.isascii())
        return ascii_words / len(words) > 0.8


def _remove_pii(text: str) -> str:
    """Remove personally identifiable information from text.

    Replaces emails, phone numbers, and SSNs with generic placeholders.

    Args:
        text: Input text.

    Returns:
        Text with PII replaced.
    """
    text = _EMAIL_PATTERN.sub("[EMAIL]", text)
    text = _PHONE_PATTERN.sub("[PHONE]", text)
    text = _SSN_PATTERN.sub("[SSN]", text)
    return text


def _is_toxic(text: str) -> bool:
    """Check if text contains toxic content.

    Uses Detoxify if available; falls back to wordlist check.

    Args:
        text: Input text.

    Returns:
        True if text is considered toxic.
    """
    text_lower = text.lower()

    # Quick wordlist check
    for term in _TOXIC_TERMS:
        if term in text_lower:
            return True

    # Detoxify check (optional, heavier)
    try:
        from detoxify import Detoxify
        results = Detoxify("original").predict(text[:512])
        return results.get("toxicity", 0) > 0.7
    except ImportError:
        pass
    except Exception as e:
        logger.debug("Detoxify check failed: %s", e)

    return False


def _normalize_text(text: str) -> str:
    """Normalize unicode and whitespace in text.

    Args:
        text: Input text.

    Returns:
        Normalized text.
    """
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class DataQualityValidator:
    """Validates and deduplicates HEP training examples.

    Args:
        minhash_threshold: Jaccard similarity threshold for deduplication (0-1).
        min_length: Minimum character length for answers.
        max_length: Maximum character length for answers.
        num_perm: Number of MinHash permutations.
    """

    def __init__(
        self,
        minhash_threshold: float = 0.8,
        min_length: int = 20,
        max_length: int = 4000,
        num_perm: int = 128,
    ) -> None:
        self.minhash_threshold = minhash_threshold
        self.min_length = min_length
        self.max_length = max_length
        self.num_perm = num_perm
        self._lsh = MinHashLSH(threshold=minhash_threshold, num_perm=num_perm)
        self._stats = {
            "total": 0,
            "passed": 0,
            "rejected_length": 0,
            "rejected_language": 0,
            "rejected_duplicate": 0,
            "rejected_toxic": 0,
            "rejected_missing_fields": 0,
            "pii_removed": 0,
        }

    def _validate_single(
        self,
        example: Dict[str, Any],
        idx: int,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Validate a single example.

        Args:
            example: Raw example dict with 'question' and 'answer' keys.
            idx: Example index (for unique LSH keys).

        Returns:
            Tuple of (validated_example_or_None, rejection_reason_or_empty).
        """
        # Check required fields
        question = example.get("question", "")
        answer = example.get("answer", "")
        if not question or not answer:
            return None, "missing_fields"

        # Normalize text
        question = _normalize_text(question)
        answer = _normalize_text(answer)

        # Length filter (check combined length)
        combined_len = len(question) + len(answer)
        if len(answer) < self.min_length or combined_len > self.max_length * 2:
            return None, "length"

        # Language filter
        combined = f"{question} {answer}"
        if not _is_english(combined):
            return None, "language"

        # Toxicity filter
        if _is_toxic(combined):
            return None, "toxic"

        # PII removal
        cleaned_question = _remove_pii(question)
        cleaned_answer = _remove_pii(answer)
        pii_removed = cleaned_question != question or cleaned_answer != answer
        if pii_removed:
            self._stats["pii_removed"] += 1

        # MinHash deduplication
        mh = _build_minhash(f"{cleaned_question} {cleaned_answer}", self.num_perm)
        key = f"ex_{idx}"
        try:
            neighbors = self._lsh.query(mh)
            if neighbors:
                return None, "duplicate"
            self._lsh.insert(key, mh)
        except ValueError:
            # Key already inserted (shouldn't happen but handle gracefully)
            return None, "duplicate"

        validated = dict(example)
        validated["question"] = cleaned_question
        validated["answer"] = cleaned_answer
        return validated, ""

    def validate_batch(
        self,
        examples: List[Dict[str, Any]],
        show_progress: bool = True,
    ) -> List[Dict[str, Any]]:
        """Validate a batch of examples.

        Args:
            examples: List of raw example dicts.
            show_progress: Show tqdm progress bar.

        Returns:
            List of validated (deduplicated, filtered) examples.
        """
        self._stats["total"] = len(examples)
        validated: List[Dict] = []

        iterator = tqdm(enumerate(examples), total=len(examples), desc="Validating") \
            if show_progress else enumerate(examples)

        for idx, example in iterator:
            result, reason = self._validate_single(example, idx)
            if result is not None:
                validated.append(result)
                self._stats["passed"] += 1
            else:
                key = f"rejected_{reason}"
                self._stats[key] = self._stats.get(key, 0) + 1

        logger.info(
            "Validation stats: total=%d passed=%d rejected=%d "
            "(length=%d lang=%d dup=%d toxic=%d missing=%d pii_removed=%d)",
            self._stats["total"],
            self._stats["passed"],
            self._stats["total"] - self._stats["passed"],
            self._stats.get("rejected_length", 0),
            self._stats.get("rejected_language", 0),
            self._stats.get("rejected_duplicate", 0),
            self._stats.get("rejected_toxic", 0),
            self._stats.get("rejected_missing_fields", 0),
            self._stats.get("pii_removed", 0),
        )
        return validated

    def get_stats(self) -> Dict[str, int]:
        """Return validation statistics.

        Returns:
            Dict of statistic name → count.
        """
        return dict(self._stats)
