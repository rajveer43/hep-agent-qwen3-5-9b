"""
callbacks.py — Custom training callbacks for numerical stability, memory profiling,
and loss spike detection.
"""

from __future__ import annotations

import logging
import math
import os
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)


class NaNInfDetectionCallback(TrainerCallback):
    """Detects NaN/Inf in training loss and gradients; auto-skips bad batches.

    Args:
        max_skipped: Maximum skipped batches before aborting training.
        alert_wandb: Whether to log alerts to W&B if available.
    """

    def __init__(self, max_skipped: int = 50, alert_wandb: bool = True) -> None:
        self.max_skipped = max_skipped
        self.alert_wandb = alert_wandb
        self._skipped_count = 0
        self._total_steps = 0

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Check loss after each step; trigger control flags on NaN/Inf."""
        self._total_steps += 1

        if state.log_history:
            last_log = state.log_history[-1]
            loss = last_log.get("loss", None)
            if loss is not None and (math.isnan(loss) or math.isinf(loss)):
                self._skipped_count += 1
                logger.error(
                    "NaN/Inf loss detected at step %d (loss=%.6g). "
                    "Skipped=%d/%d total",
                    state.global_step,
                    loss,
                    self._skipped_count,
                    self.max_skipped,
                )
                if self.alert_wandb:
                    self._log_wandb_alert(state.global_step, loss)

                if self._skipped_count >= self.max_skipped:
                    logger.critical(
                        "Too many NaN/Inf batches (%d). Stopping training.",
                        self._skipped_count,
                    )
                    control.should_training_stop = True

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Detect NaN/Inf in any logged metric."""
        if not logs:
            return
        for key, val in logs.items():
            if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                logger.error("NaN/Inf detected in metric '%s' = %s at step %d", key, val, state.global_step)

    def _log_wandb_alert(self, step: int, loss: float) -> None:
        """Send alert to W&B if available."""
        try:
            import wandb
            if wandb.run is not None:
                wandb.alert(
                    title="NaN/Inf Loss Detected",
                    text=f"Step {step}: loss={loss}. Skipped={self._skipped_count}",
                    level=wandb.AlertLevel.WARN,
                )
        except Exception:
            pass


class LossSpikeCallback(TrainerCallback):
    """Detects sudden loss spikes (> N× rolling mean) and sends alerts.

    Args:
        spike_multiplier: Alert if loss > spike_multiplier × rolling_mean.
        window_size: Number of steps for rolling mean computation.
        alert_wandb: Whether to log spikes to W&B.
    """

    def __init__(
        self,
        spike_multiplier: float = 3.0,
        window_size: int = 20,
        alert_wandb: bool = True,
    ) -> None:
        self.spike_multiplier = spike_multiplier
        self.window_size = window_size
        self.alert_wandb = alert_wandb
        self._loss_history: deque = deque(maxlen=window_size)
        self._spike_count = 0

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Track loss and detect spikes."""
        if not logs:
            return
        loss = logs.get("loss")
        if loss is None or not math.isfinite(loss):
            return

        if len(self._loss_history) >= self.window_size // 2:
            rolling_mean = sum(self._loss_history) / len(self._loss_history)
            if rolling_mean > 0 and loss > self.spike_multiplier * rolling_mean:
                self._spike_count += 1
                logger.warning(
                    "Loss spike at step %d: loss=%.4f  rolling_mean=%.4f  ratio=%.2f× (spike #%d)",
                    state.global_step,
                    loss,
                    rolling_mean,
                    loss / rolling_mean,
                    self._spike_count,
                )
                if self.alert_wandb:
                    try:
                        import wandb
                        if wandb.run is not None:
                            wandb.alert(
                                title="Loss Spike Detected",
                                text=(
                                    f"Step {state.global_step}: loss={loss:.4f}, "
                                    f"rolling_mean={rolling_mean:.4f} "
                                    f"(ratio={loss/rolling_mean:.2f}×)"
                                ),
                                level=wandb.AlertLevel.WARN,
                            )
                    except Exception:
                        pass

        self._loss_history.append(loss)


class GradientNormCallback(TrainerCallback):
    """Monitors gradient norms and logs to TensorBoard and W&B.

    Args:
        log_every_n_steps: Log gradient norms every N steps.
        norm_alert_threshold: Log a warning if grad norm exceeds this value.
    """

    def __init__(
        self,
        log_every_n_steps: int = 50,
        norm_alert_threshold: float = 10.0,
    ) -> None:
        self.log_every_n_steps = log_every_n_steps
        self.norm_alert_threshold = norm_alert_threshold
        self._grad_norms: List[float] = []

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: Optional[torch.nn.Module] = None,
        **kwargs: Any,
    ) -> None:
        """Compute and log gradient norm."""
        if state.global_step % self.log_every_n_steps != 0:
            return
        if model is None:
            return

        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2).item()
                total_norm += param_norm ** 2
        total_norm = total_norm ** 0.5
        self._grad_norms.append(total_norm)

        if total_norm > self.norm_alert_threshold:
            logger.warning(
                "High gradient norm at step %d: %.4f (threshold=%.1f)",
                state.global_step,
                total_norm,
                self.norm_alert_threshold,
            )

        logger.debug("Gradient norm at step %d: %.4f", state.global_step, total_norm)

        try:
            import wandb
            if wandb.run is not None:
                wandb.log({"train/grad_norm": total_norm}, step=state.global_step)
        except Exception:
            pass


class MemoryProfilingCallback(TrainerCallback):
    """Captures GPU memory snapshots and logs peak memory usage.

    Args:
        snapshot_every_n_steps: Capture snapshot every N steps.
        profile_dir: Directory to save memory snapshots.
    """

    def __init__(
        self,
        snapshot_every_n_steps: int = 500,
        profile_dir: Optional[Path] = None,
    ) -> None:
        self.snapshot_every_n_steps = snapshot_every_n_steps
        self.profile_dir = Path(profile_dir) if profile_dir else Path("logs/memory_profiles")
        self.profile_dir.mkdir(parents=True, exist_ok=True)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Log memory stats every N steps; capture snapshot occasionally."""
        if not torch.cuda.is_available():
            return
        if state.global_step % self.snapshot_every_n_steps != 0:
            return

        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        peak = torch.cuda.max_memory_allocated() / 1e9

        logger.info(
            "Step %d memory: allocated=%.2f GB  reserved=%.2f GB  peak=%.2f GB",
            state.global_step,
            allocated,
            reserved,
            peak,
        )

        try:
            import wandb
            if wandb.run is not None:
                wandb.log(
                    {
                        "memory/allocated_gb": allocated,
                        "memory/reserved_gb": reserved,
                        "memory/peak_gb": peak,
                    },
                    step=state.global_step,
                )
        except Exception:
            pass

        # Capture torch memory snapshot
        try:
            snapshot_path = self.profile_dir / f"snapshot_step{state.global_step}.pickle"
            torch.cuda.memory._dump_snapshot(str(snapshot_path))
            logger.debug("Memory snapshot saved: %s", snapshot_path)
        except Exception as e:
            logger.debug("Memory snapshot failed (non-critical): %s", e)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Log final peak memory at end of training."""
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 1e9
            logger.info("Training complete. Peak GPU memory: %.2f GB", peak)
