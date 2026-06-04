"""
test_data_pipeline.py — Unit tests for the data preparation pipeline.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.formatters.chatml_format import ChatMLFormatter
from data.formatters.gemma_format import GemmaFormatter
from data.sources.synthetic_qa import SyntheticQASource
from data.validators.data_quality import DataQualityValidator


class TestChatMLFormatter:
    """Tests for ChatMLFormatter."""

    def test_basic_format(self):
        fmt = ChatMLFormatter()
        result = fmt.format(user="What is the Higgs boson?", assistant="The Higgs boson is...")
        assert "<|im_start|>system" in result
        assert "<|im_start|>user" in result
        assert "What is the Higgs boson?" in result
        assert "<|im_start|>assistant" in result
        assert "The Higgs boson is..." in result
        assert "<|im_end|>" in result

    def test_format_with_custom_system(self):
        fmt = ChatMLFormatter()
        result = fmt.format(
            user="Q", assistant="A", system="Custom system prompt"
        )
        assert "Custom system prompt" in result

    def test_empty_user_raises(self):
        fmt = ChatMLFormatter()
        with pytest.raises(ValueError, match="empty"):
            fmt.format(user="", assistant="Some answer")

    def test_empty_assistant_raises(self):
        fmt = ChatMLFormatter()
        with pytest.raises(ValueError, match="empty"):
            fmt.format(user="Question?", assistant="")

    def test_extract_response(self):
        fmt = ChatMLFormatter()
        full = fmt.format(user="Question?", assistant="My answer here.")
        extracted = fmt.extract_response(full)
        assert extracted == "My answer here."

    def test_get_prompt_only(self):
        fmt = ChatMLFormatter()
        prompt = fmt.get_prompt_only("Test question")
        assert "<|im_start|>user" in prompt
        assert "<|im_start|>assistant" in prompt
        assert "Test question" in prompt
        assert "<|im_end|>" not in prompt.rsplit("<|im_start|>assistant", 1)[-1]


class TestGemmaFormatter:
    """Tests for GemmaFormatter."""

    def test_basic_format(self):
        fmt = GemmaFormatter()
        result = fmt.format(user="Test question", assistant="Test answer")
        assert "<start_of_turn>user" in result
        assert "<start_of_turn>model" in result
        assert "Test question" in result
        assert "Test answer" in result
        assert "<end_of_turn>" in result

    def test_system_prepended_to_user(self):
        fmt = GemmaFormatter()
        result = fmt.format(user="Q", assistant="A", system="Physics expert")
        assert "Physics expert" in result
        first_user_idx = result.index("<start_of_turn>user")
        sys_idx = result.index("Physics expert")
        assert sys_idx > first_user_idx

    def test_bos_token_present(self):
        fmt = GemmaFormatter()
        result = fmt.format(user="Q", assistant="A")
        assert result.startswith("<bos>")


class TestDataQualityValidator:
    """Tests for DataQualityValidator."""

    def test_basic_validation_passes(self):
        validator = DataQualityValidator(min_length=10, max_length=500)
        examples = [
            {"question": "What is the Higgs boson?", "answer": "The Higgs boson is a fundamental particle."},
            {"question": "Explain QCD.", "answer": "Quantum Chromodynamics describes the strong force."},
        ]
        result = validator.validate_batch(examples, show_progress=False)
        assert len(result) == 2

    def test_length_filter_rejects_short(self):
        validator = DataQualityValidator(min_length=100, max_length=10000)
        examples = [
            {"question": "Q", "answer": "A"},
        ]
        result = validator.validate_batch(examples, show_progress=False)
        assert len(result) == 0

    def test_missing_fields_rejected(self):
        validator = DataQualityValidator()
        examples = [
            {"question": "Test?"},
            {"answer": "No question field"},
            {},
        ]
        result = validator.validate_batch(examples, show_progress=False)
        assert len(result) == 0

    def test_duplicate_rejected(self):
        validator = DataQualityValidator(minhash_threshold=0.8)
        text = "What is the invariant mass formula in particle physics? " * 5
        examples = [
            {"question": text, "answer": text},
            {"question": text, "answer": text},
        ]
        result = validator.validate_batch(examples, show_progress=False)
        assert len(result) == 1

    def test_pii_removal(self):
        validator = DataQualityValidator()
        examples = [
            {
                "question": "Contact physicist@cern.ch for details about this experiment.",
                "answer": "Please email test@example.com or call 555-123-4567 for information.",
            }
        ]
        result = validator.validate_batch(examples, show_progress=False)
        if result:
            answer = result[0]["answer"]
            assert "@" not in answer or "[EMAIL]" in answer

    def test_stats_tracking(self):
        validator = DataQualityValidator()
        examples = [
            {"question": "Valid question about physics?", "answer": "Valid answer about particles."},
            {"question": "", "answer": "No question."},
        ]
        validator.validate_batch(examples, show_progress=False)
        stats = validator.get_stats()
        assert stats["total"] == 2
        assert stats["rejected_missing_fields"] >= 1


class TestSyntheticQASource:
    """Tests for SyntheticQASource."""

    def test_generates_examples(self):
        import asyncio
        source = SyntheticQASource(num_examples=20, seed=42)
        examples = asyncio.run(source.fetch())
        assert len(examples) > 0

    def test_required_fields(self):
        import asyncio
        source = SyntheticQASource(num_examples=10, seed=42)
        examples = asyncio.run(source.fetch())
        for ex in examples:
            assert "question" in ex
            assert "answer" in ex
            assert "source" in ex
            assert "topic" in ex
            assert len(ex["question"]) > 10
            assert len(ex["answer"]) > 10

    def test_physics_content(self):
        import asyncio
        source = SyntheticQASource(num_examples=20, seed=42)
        examples = asyncio.run(source.fetch())
        topics = {ex["topic"] for ex in examples}
        assert topics & {"kinematics", "particles", "detectors", "theory"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
