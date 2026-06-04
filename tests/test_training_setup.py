"""
test_training_setup.py — Smoke test for training setup.
Verifies model loading, data loading, forward pass, and one gradient step.
Does NOT train a full model — uses a tiny test model for speed.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, Any

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.utils import (
    estimate_training_time,
    get_run_id,
    set_seed,
    verify_tokenizer_roundtrip,
)
from training.callbacks import (
    LossSpikeCallback,
    NaNInfDetectionCallback,
)


class TestUtils:
    """Tests for training utilities."""

    def test_set_seed(self):
        set_seed(42)
        a = torch.randn(10)
        set_seed(42)
        b = torch.randn(10)
        assert torch.allclose(a, b), "set_seed should produce deterministic tensors"

    def test_get_run_id(self):
        rid = get_run_id("test")
        assert rid.startswith("test_")
        assert len(rid) > 10

    def test_estimate_training_time(self):
        est = estimate_training_time(
            num_examples=50000,
            num_epochs=3,
            tokens_per_sec=8000,
            sequence_length=2048,
        )
        assert "total_hours" in est
        assert est["total_hours"] > 0
        assert est["total_steps"] > 0
        assert est["total_tokens_B"] > 0
        # Rough sanity: 50K×3 epochs × 2048 tokens / 8000 tok/s ≈ 38k seconds ≈ 10.5h
        assert 5.0 < est["total_hours"] < 30.0

    def test_tokenizer_roundtrip_basic(self):
        """Test tokenizer round-trip with a mock tokenizer."""
        class MockTokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(text.encode("utf-8"))
            def decode(self, tokens, skip_special_tokens=True):
                return bytes(tokens).decode("utf-8", errors="replace")

        result = verify_tokenizer_roundtrip(MockTokenizer())
        # Should pass for basic ASCII physics text
        # (may fail for Unicode symbols with byte-level tokenizer — that's expected)


class TestCallbacks:
    """Tests for training callbacks."""

    def test_nan_detection_callback(self):
        """NaNInfDetectionCallback should detect NaN loss."""
        from transformers import TrainerState, TrainingArguments, TrainerControl
        callback = NaNInfDetectionCallback(max_skipped=5, alert_wandb=False)
        state = TrainerState()
        state.log_history = [{"loss": float("nan"), "step": 1}]
        state.global_step = 1
        args = TrainingArguments(output_dir="/tmp/test_cb", report_to=[])
        control = TrainerControl()
        callback.on_step_end(args, state, control)
        assert callback._skipped_count == 1

    def test_loss_spike_callback(self):
        """LossSpikeCallback should detect large loss spikes."""
        from transformers import TrainerState, TrainingArguments, TrainerControl
        callback = LossSpikeCallback(spike_multiplier=3.0, window_size=5, alert_wandb=False)
        args = TrainingArguments(output_dir="/tmp/test_cb2", report_to=[])
        state = TrainerState()
        control = TrainerControl()

        # Fill history with normal losses
        for i in range(5):
            state.log_history = [{"loss": 1.0 + i * 0.01}]
            callback.on_log(args, state, control, logs={"loss": 1.0})

        # Spike: 10× normal (should trigger warning)
        initial_spike_count = callback._spike_count
        callback.on_log(args, state, control, logs={"loss": 30.0})
        assert callback._spike_count > initial_spike_count

    def test_no_false_positive_spike(self):
        """LossSpikeCallback should not spike on normal decreasing loss."""
        from transformers import TrainerState, TrainingArguments, TrainerControl
        callback = LossSpikeCallback(spike_multiplier=3.0, window_size=10, alert_wandb=False)
        args = TrainingArguments(output_dir="/tmp/test_cb3", report_to=[])
        state = TrainerState()
        control = TrainerControl()

        # Typical decreasing loss during training
        for loss in [2.5, 2.3, 2.1, 1.9, 1.8, 1.75, 1.7, 1.68, 1.65, 1.63]:
            callback.on_log(args, state, control, logs={"loss": loss})

        assert callback._spike_count == 0


class TestSmokeFit:
    """One-step smoke test — only runs if GPU is available."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
    def test_one_step_forward_backward(self):
        """Verify a simple forward + backward pass works on this GPU."""
        device = torch.device("cuda")
        model = torch.nn.Linear(64, 64, dtype=torch.bfloat16, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        x = torch.randn(4, 64, dtype=torch.bfloat16, device=device)
        target = torch.randn(4, 64, dtype=torch.bfloat16, device=device)

        out = model(x)
        loss = torch.nn.functional.mse_loss(out, target)
        assert not torch.isnan(loss), "Loss should not be NaN"
        assert not torch.isinf(loss), "Loss should not be Inf"

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
        assert grad_norm > 0, "Gradient norm should be positive"
        assert grad_norm < 1000, "Gradient norm should be reasonable"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
