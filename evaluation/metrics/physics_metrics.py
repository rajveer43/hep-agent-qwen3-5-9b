"""
physics_metrics.py — Domain-specific scoring metrics for HEP evaluation.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def numeric_match(
    predicted: Optional[float],
    expected: float,
    tolerance_pct: float = 1.0,
) -> bool:
    """Check if a predicted number matches expected within relative tolerance.

    Args:
        predicted: Predicted value (None counts as incorrect).
        expected: Expected value.
        tolerance_pct: Acceptable percentage deviation.

    Returns:
        True if prediction is within tolerance.
    """
    if predicted is None:
        return False
    if abs(expected) < 1e-15:
        return abs(predicted) < tolerance_pct / 100.0
    return abs(predicted - expected) / abs(expected) <= tolerance_pct / 100.0


def unit_check(response: str, expected_unit: str) -> bool:
    """Check if the response contains the expected physical unit.

    Args:
        response: Model response text.
        expected_unit: Expected unit string (e.g., 'GeV', 'pb', '%').

    Returns:
        True if unit appears in response.
    """
    return expected_unit.lower() in response.lower()


def formula_match(response: str, expected_formula_keywords: List[str]) -> float:
    """Check how many expected formula keywords appear in the response.

    Args:
        response: Model response text.
        expected_formula_keywords: List of keywords/symbols to look for.

    Returns:
        Fraction of keywords found (0.0-1.0).
    """
    if not expected_formula_keywords:
        return 0.0
    response_lower = response.lower()
    found = sum(1 for kw in expected_formula_keywords if kw.lower() in response_lower)
    return found / len(expected_formula_keywords)


def physics_terminology_score(response: str) -> float:
    """Score response based on density of correct physics terminology.

    Args:
        response: Model response text.

    Returns:
        Score from 0 (no terminology) to 1 (rich physics vocabulary).
    """
    physics_terms = {
        "high_value": [
            "feynman", "lagrangian", "hamiltonian", "propagator", "vertex",
            "parton", "pdf", "bjorken", "mandelstam", "lorentz invariant",
            "color factor", "coupling constant", "renormalization", "qcd",
            "electroweak", "higgs mechanism", "spontaneous symmetry breaking",
        ],
        "medium_value": [
            "cross section", "branching ratio", "decay width", "invariant mass",
            "4-momentum", "rapidity", "pseudorapidity", "transverse momentum",
            "center of mass", "rest frame", "boost", "beta", "gamma", "lorentz",
            "quark", "gluon", "lepton", "boson", "fermion", "hadron",
        ],
        "low_value": [
            "energy", "momentum", "mass", "charge", "spin", "particle",
            "detector", "collision", "decay", "electron", "muon", "proton",
        ],
    }
    response_lower = response.lower()
    score = 0.0
    max_score = 0.0
    max_score += len(physics_terms["high_value"]) * 3.0
    max_score += len(physics_terms["medium_value"]) * 2.0
    max_score += len(physics_terms["low_value"]) * 1.0

    for term in physics_terms["high_value"]:
        if term in response_lower:
            score += 3.0
    for term in physics_terms["medium_value"]:
        if term in response_lower:
            score += 2.0
    for term in physics_terms["low_value"]:
        if term in response_lower:
            score += 1.0

    return min(score / max(max_score, 1.0), 1.0)


def bootstrap_confidence_interval(
    scores: List[float],
    confidence: float = 0.95,
    n_samples: int = 1000,
    random_seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute bootstrap confidence interval for a list of scores.

    Args:
        scores: List of numeric scores.
        confidence: Confidence level (0-1).
        n_samples: Number of bootstrap resamples.
        random_seed: Seed for reproducibility.

    Returns:
        Tuple of (mean, lower_bound, upper_bound).
    """
    if not scores:
        return 0.0, 0.0, 0.0

    rng = np.random.default_rng(random_seed)
    arr = np.array(scores)
    mean = float(np.mean(arr))

    bootstrap_means = []
    for _ in range(n_samples):
        sample = rng.choice(arr, size=len(arr), replace=True)
        bootstrap_means.append(float(np.mean(sample)))

    alpha = 1 - confidence
    lower = float(np.percentile(bootstrap_means, 100 * alpha / 2))
    upper = float(np.percentile(bootstrap_means, 100 * (1 - alpha / 2)))

    return mean, lower, upper


def compute_benchmark_summary(
    base_results: Dict[str, Any],
    ft_results: Dict[str, Any],
    regression_threshold: float = 0.03,
) -> Dict[str, Any]:
    """Compute summary comparing base vs fine-tuned benchmark results.

    Args:
        base_results: Base model results dict.
        ft_results: Fine-tuned model results dict.
        regression_threshold: Delta below which a drop is flagged as regression.

    Returns:
        Summary dict with improvements, regressions, and per-benchmark delta.
    """
    summary: Dict[str, Any] = {
        "improvements": [],
        "regressions": [],
        "neutral": [],
        "per_benchmark": {},
    }

    base_benchmarks = base_results.get("benchmarks", {})
    ft_benchmarks = ft_results.get("benchmarks", {})

    all_bench_names = set(base_benchmarks) | set(ft_benchmarks)

    for bench_name in all_bench_names:
        base_r = base_benchmarks.get(bench_name, {})
        ft_r = ft_benchmarks.get(bench_name, {})

        base_score = _extract_primary_metric(base_r)
        ft_score = _extract_primary_metric(ft_r)

        if base_score is None or ft_score is None:
            continue

        delta = ft_score - base_score
        summary["per_benchmark"][bench_name] = {
            "base": round(base_score, 4),
            "finetuned": round(ft_score, 4),
            "delta": round(delta, 4),
            "delta_pct": round(delta * 100, 2),
        }

        if delta > 0.005:
            summary["improvements"].append(bench_name)
        elif delta < -regression_threshold:
            summary["regressions"].append(bench_name)
        else:
            summary["neutral"].append(bench_name)

    return summary


def _extract_primary_metric(bench_result: Dict[str, Any]) -> Optional[float]:
    """Extract the primary metric value from a benchmark result.

    Args:
        bench_result: Benchmark result dict.

    Returns:
        Primary metric value or None.
    """
    results = bench_result.get("results", {})
    if not results:
        return None

    # Try common metric names in order of preference
    for metric_key in ["acc_norm,none", "acc,none", "exact_match,none", "f1,none", "rouge_l"]:
        for task_results in results.values():
            if isinstance(task_results, dict):
                val = task_results.get(metric_key)
                if val is not None:
                    return float(val)

    # For custom benchmarks
    metrics = bench_result.get("metrics", {})
    for metric_key in ["rouge_l", "exact_match", "exact_match_numeric", "acc"]:
        if metric_key in metrics:
            return float(metrics[metric_key])

    return None
