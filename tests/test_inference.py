"""
test_inference.py — Tests for inference utilities and metric computation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.metrics.exact_match import (
    _extract_choice,
    exact_match_score,
    multiple_choice_score,
    normalize_answer,
)
from evaluation.metrics.physics_metrics import (
    bootstrap_confidence_interval,
    formula_match,
    numeric_match,
    physics_terminology_score,
    unit_check,
)
from evaluation.benchmarks.physics_calculations import (
    _extract_numeric_answer,
    _numeric_match,
)


class TestExactMatch:
    """Tests for exact match metric."""

    def test_exact_match_identical(self):
        preds = ["The Higgs boson", "QCD"]
        refs = ["The Higgs boson", "QCD"]
        assert exact_match_score(preds, refs) == 1.0

    def test_exact_match_all_wrong(self):
        preds = ["Wrong answer", "Also wrong"]
        refs = ["Correct answer", "Also correct"]
        assert exact_match_score(preds, refs) == 0.0

    def test_exact_match_normalized(self):
        preds = ["The Higgs Boson."]
        refs = ["the higgs boson"]
        score = exact_match_score(preds, refs, normalize=True)
        assert score == 1.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            exact_match_score(["a", "b"], ["c"])

    def test_empty_returns_zero(self):
        assert exact_match_score([], []) == 0.0

    def test_normalize_answer_strips_punctuation(self):
        assert normalize_answer("Hello, World!") == "hello world"

    def test_extract_choice_letter(self):
        assert _extract_choice("The answer is A") == "A"
        assert _extract_choice("I choose B.") == "B"
        assert _extract_choice("(C) is correct") == "C"
        assert _extract_choice("The correct answer is D.") == "D"

    def test_multiple_choice_score(self):
        preds = ["The answer is A.", "The answer is B.", "The answer is D."]
        refs = ["A", "B", "C"]
        score = multiple_choice_score(preds, refs)
        assert abs(score - 2 / 3) < 1e-6


class TestPhysicsMetrics:
    """Tests for physics-specific metrics."""

    def test_numeric_match_exact(self):
        assert numeric_match(125.25, 125.25, tolerance_pct=1.0)

    def test_numeric_match_within_tolerance(self):
        assert numeric_match(125.0, 125.25, tolerance_pct=1.0)

    def test_numeric_match_outside_tolerance(self):
        assert not numeric_match(100.0, 125.25, tolerance_pct=1.0)

    def test_numeric_match_none(self):
        assert not numeric_match(None, 125.25)

    def test_unit_check_gev(self):
        response = "The mass is 125.25 GeV/c²."
        assert unit_check(response, "GeV")
        assert not unit_check(response, "TeV")

    def test_formula_match(self):
        response = "The invariant mass is M² = E² - p² using four-momentum."
        keywords = ["invariant mass", "momentum"]
        score = formula_match(response, keywords)
        assert score == 1.0

    def test_formula_match_partial(self):
        response = "Energy conservation applies here."
        keywords = ["invariant mass", "four-momentum", "energy"]
        score = formula_match(response, keywords)
        assert 0.0 < score < 1.0

    def test_physics_terminology_score(self):
        good_response = (
            "The Higgs mechanism via spontaneous symmetry breaking gives masses "
            "to W and Z bosons. The Feynman diagram shows a coupling constant "
            "interaction with the QCD vacuum."
        )
        poor_response = "It is a particle that does stuff with energy."

        good_score = physics_terminology_score(good_response)
        poor_score = physics_terminology_score(poor_response)
        assert good_score > poor_score
        assert 0.0 <= good_score <= 1.0

    def test_bootstrap_ci(self):
        scores = [0.7, 0.75, 0.8, 0.72, 0.78, 0.76, 0.74, 0.79]
        mean, lower, upper = bootstrap_confidence_interval(scores, n_samples=100)
        assert lower <= mean <= upper
        assert lower > 0.0
        assert upper < 1.0


class TestPhysicsCalculationExtraction:
    """Tests for numeric answer extraction from physics text."""

    def test_extract_numeric_equals(self):
        text = "Therefore M = 125.25 GeV/c²"
        val = _extract_numeric_answer(text)
        assert val is not None
        assert abs(val - 125.25) < 0.01

    def test_extract_numeric_bold(self):
        text = "The result is **45.594** GeV/c"
        val = _extract_numeric_answer(text)
        assert val is not None
        assert abs(val - 45.594) < 0.01

    def test_extract_scientific_notation(self):
        text = "τ = 2.638e-25 seconds"
        val = _extract_numeric_answer(text)
        assert val is not None
        assert abs(val - 2.638e-25) / 2.638e-25 < 0.01

    def test_numeric_match_within_1pct(self):
        assert _numeric_match(125.0, 125.25, tolerance_pct=1.0)
        assert not _numeric_match(100.0, 125.25, tolerance_pct=1.0)
        assert not _numeric_match(None, 125.25, tolerance_pct=1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
