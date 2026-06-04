"""
training_dashboard.py — Real-time training stats viewer (terminal-based).
Reads from TensorBoard event files and GPU monitor CSV.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _read_latest_gpu_metrics(log_dir: Path) -> Optional[Dict[str, float]]:
    """Read the most recent GPU metrics sample from CSV.

    Args:
        log_dir: Directory containing GPU metrics CSV files.

    Returns:
        Latest metrics dict or None.
    """
    csv_files = sorted(log_dir.glob("gpu_metrics_*.csv"), key=os.path.getmtime)
    if not csv_files:
        return None

    latest = csv_files[-1]
    last_row = None
    try:
        with open(latest) as f:
            reader = csv.DictReader(f)
            for row in reader:
                last_row = row
    except Exception:
        return None

    if last_row:
        return {k: float(v) if v else 0.0 for k, v in last_row.items() if k != "datetime"}
    return None


def _read_latest_training_metrics(log_dir: Path) -> Optional[Dict[str, Any]]:
    """Read latest training metrics from TensorBoard event files.

    Args:
        log_dir: TensorBoard log directory.

    Returns:
        Dict with latest loss, learning rate, etc.
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(log_dir))
        ea.Reload()

        metrics = {}
        for tag in ea.Tags().get("scalars", []):
            events = ea.Scalars(tag)
            if events:
                metrics[tag] = events[-1].value
        return metrics
    except Exception:
        return None


def _format_bar(value: float, max_val: float = 100.0, width: int = 20) -> str:
    """Format a simple ASCII progress bar.

    Args:
        value: Current value.
        max_val: Maximum value.
        width: Bar width in characters.

    Returns:
        Formatted bar string like '[====    ]'.
    """
    pct = min(max(value / max(max_val, 1e-9), 0.0), 1.0)
    filled = int(pct * width)
    bar = "=" * filled + " " * (width - filled)
    return f"[{bar}]"


def display_dashboard(
    gpu_log_dir: Path,
    tb_log_dir: Path,
    refresh_s: int = 5,
    max_iterations: int = -1,
) -> None:
    """Display a live terminal dashboard.

    Args:
        gpu_log_dir: GPU metrics CSV directory.
        tb_log_dir: TensorBoard logs directory.
        refresh_s: Refresh interval in seconds.
        max_iterations: Stop after this many refreshes (-1 = infinite).
    """
    iteration = 0
    print("\033[2J\033[H", end="")  # Clear screen

    while max_iterations < 0 or iteration < max_iterations:
        gpu = _read_latest_gpu_metrics(gpu_log_dir)
        train = _read_latest_training_metrics(tb_log_dir)

        lines = [
            f"\n{'═' * 60}",
            f"  HEP-Agent MI300X Training Dashboard  [{time.strftime('%H:%M:%S')}]",
            f"{'═' * 60}",
            "",
        ]

        if gpu:
            util = gpu.get("gpu_util_pct", 0.0)
            mem_used = gpu.get("mem_used_gb", 0.0)
            mem_total = gpu.get("mem_total_gb", 192.0)
            temp = gpu.get("temp_c", 0.0)
            power = gpu.get("power_w", 0.0)
            energy = gpu.get("cumulative_energy_wh", 0.0)

            lines += [
                "  GPU Status (AMD MI300X)",
                f"  Utilization: {util:5.1f}%  {_format_bar(util)}",
                f"  HBM3 Memory: {mem_used:5.1f}/{mem_total:.0f} GB  "
                f"{_format_bar(mem_used, mem_total)}",
                f"  Temperature: {temp:5.1f} °C  {'⚠️ HOT!' if temp > 85 else '✓'}",
                f"  Power:       {power:5.0f} W",
                f"  Energy:      {energy:.2f} Wh ({energy/1000:.4f} kWh)",
                "",
            ]
        else:
            lines += ["  GPU Status: N/A (rocm-smi or CSV not found)", ""]

        if train:
            loss = train.get("train/loss", train.get("loss"))
            eval_loss = train.get("eval/loss", train.get("eval_loss"))
            lr = train.get("train/learning_rate")
            step = int(train.get("train/global_step", 0))
            grad_norm = train.get("train/grad_norm")

            lines += ["  Training Metrics"]
            if loss:
                lines.append(f"  Train Loss:  {loss:.4f}")
            if eval_loss:
                lines.append(f"  Val Loss:    {eval_loss:.4f}")
            if lr:
                lines.append(f"  Learning Rate: {lr:.2e}")
            if step:
                lines.append(f"  Global Step: {step:,}")
            if grad_norm:
                lines.append(f"  Grad Norm:   {grad_norm:.4f}")
            lines.append("")
        else:
            lines += ["  Training Metrics: N/A (TensorBoard logs not found)", ""]

        lines.append(f"{'─' * 60}")
        lines.append(f"  Refreshing every {refresh_s}s. Ctrl+C to exit.")

        # Print dashboard
        print("\033[H", end="")  # Move cursor to top
        print("\n".join(lines))
        sys.stdout.flush()

        iteration += 1
        time.sleep(refresh_s)


def main(args: argparse.Namespace) -> None:
    """Run the training dashboard."""
    gpu_log_dir = Path(args.gpu_log_dir)
    tb_log_dir = Path(args.tb_log_dir)

    try:
        display_dashboard(
            gpu_log_dir=gpu_log_dir,
            tb_log_dir=tb_log_dir,
            refresh_s=args.refresh,
        )
    except KeyboardInterrupt:
        print("\nDashboard stopped.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time training dashboard.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--gpu-log-dir", default="./monitoring/logs")
    parser.add_argument("--tb-log-dir", default="./logs/tensorboard")
    parser.add_argument("--refresh", type=int, default=5, help="Refresh interval in seconds.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
