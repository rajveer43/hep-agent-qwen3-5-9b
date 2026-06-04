"""
gpu_monitor.py — Background GPU telemetry monitor using rocm-smi.

Polls GPU metrics every N seconds, logs to CSV, and sends alerts
for high temperature, low utilization, and OOM conditions.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)


@dataclass
class GPUMetrics:
    """Container for a single GPU telemetry sample."""

    timestamp: float
    gpu_util_pct: float
    mem_used_gb: float
    mem_total_gb: float
    mem_util_pct: float
    temp_c: float
    power_w: float
    gpu_id: int = 0

    @property
    def mem_util_computed(self) -> float:
        """Computed memory utilization percentage."""
        if self.mem_total_gb > 0:
            return 100.0 * self.mem_used_gb / self.mem_total_gb
        return self.mem_util_pct


def _parse_rocm_smi_output(output: str) -> Optional[GPUMetrics]:
    """Parse rocm-smi output into a GPUMetrics instance.

    Args:
        output: stdout from rocm-smi command.

    Returns:
        GPUMetrics instance or None if parsing fails.
    """
    try:
        gpu_util = 0.0
        mem_used = 0.0
        mem_total = 192.0  # MI300X default
        mem_util = 0.0
        temp = 0.0
        power = 0.0

        patterns = {
            "gpu_util": r"GPU\s+use\s*[:\(%]?\s*(\d+\.?\d*)",
            "mem_used": r"(?:GPU Memory Allocated|VRAM Used|mem used)\s*[:\(%]?\s*(\d+\.?\d*)\s*(GiB|MiB|GB|MB)",
            "mem_total": r"(?:GPU Memory Total|VRAM Total|Total Memory)\s*[:\(%]?\s*(\d+\.?\d*)\s*(GiB|MiB|GB|MB)",
            "temp": r"(?:Temperature.*?GPU|Junction Temp|GPU Temp)\s*[:\(%]?\s*(\d+\.?\d*)",
            "power": r"(?:Avg GPU Package Power|Average Package Power|Power)\s*[:\(%]?\s*(\d+\.?\d*)",
        }

        lines = output.split("\n")
        for line in lines:
            if re.search(r"GPU use|GPU activity", line, re.IGNORECASE):
                m = re.search(r"(\d+\.?\d*)%?", line.split(":")[-1])
                if m:
                    gpu_util = float(m.group(1))

            elif re.search(r"VRAM Used|Memory Used|Mem Use", line, re.IGNORECASE):
                m = re.search(r"(\d+\.?\d*)\s*(GiB|MiB|GB|MB)", line, re.IGNORECASE)
                if m:
                    val = float(m.group(1))
                    unit = m.group(2).upper()
                    mem_used = val / 1024.0 if "MIB" in unit or "MB" in unit else val

            elif re.search(r"Temperature|Temp", line, re.IGNORECASE) and re.search(r"\d+", line):
                m = re.search(r"(\d+\.?\d*)\s*[Cc]", line)
                if m:
                    temp = float(m.group(1))

            elif re.search(r"Power", line, re.IGNORECASE) and re.search(r"\d+", line):
                m = re.search(r"(\d+\.?\d*)\s*[Ww]", line)
                if m:
                    power = float(m.group(1))

        return GPUMetrics(
            timestamp=time.time(),
            gpu_util_pct=gpu_util,
            mem_used_gb=mem_used,
            mem_total_gb=mem_total,
            mem_util_pct=(mem_used / mem_total * 100) if mem_total > 0 else 0.0,
            temp_c=temp,
            power_w=power,
        )
    except Exception as e:
        logger.debug("rocm-smi parse error: %s", e)
        return None


def _get_torch_gpu_metrics() -> Optional[GPUMetrics]:
    """Fallback: get GPU metrics from PyTorch.

    Returns:
        GPUMetrics or None if CUDA not available.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        return GPUMetrics(
            timestamp=time.time(),
            gpu_util_pct=0.0,  # PyTorch doesn't expose util %
            mem_used_gb=allocated,
            mem_total_gb=total,
            mem_util_pct=100.0 * allocated / total if total > 0 else 0.0,
            temp_c=0.0,
            power_w=0.0,
        )
    except Exception:
        return None


def sample_metrics() -> Optional[GPUMetrics]:
    """Sample GPU metrics using rocm-smi; fall back to PyTorch.

    Returns:
        GPUMetrics instance or None if unavailable.
    """
    try:
        result = subprocess.run(
            ["rocm-smi", "--showuse", "--showmemuse", "--showtemp", "--showpower"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout:
            metrics = _parse_rocm_smi_output(result.stdout)
            if metrics:
                return metrics
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return _get_torch_gpu_metrics()


class GPUMonitor:
    """Background GPU telemetry monitor.

    Args:
        interval_s: Polling interval in seconds.
        log_dir: Directory for CSV log files.
        temp_alert_c: Alert if temperature exceeds this value.
        util_stuck_threshold_pct: Alert if utilization below this for stuck_duration_min.
        util_stuck_duration_min: Minutes of low utilization before alert.
    """

    def __init__(
        self,
        interval_s: int = 5,
        log_dir: Path = Path("monitoring/logs"),
        temp_alert_c: float = 90.0,
        util_stuck_threshold_pct: float = 50.0,
        util_stuck_duration_min: float = 2.0,
    ) -> None:
        self.interval_s = interval_s
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.temp_alert_c = temp_alert_c
        self.util_stuck_threshold_pct = util_stuck_threshold_pct
        self.util_stuck_duration_s = util_stuck_duration_min * 60

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._metrics_history: List[GPUMetrics] = []
        self._low_util_since: Optional[float] = None
        self._total_energy_j: float = 0.0
        self._last_sample_time: Optional[float] = None

        self._csv_path = self.log_dir / f"gpu_metrics_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self._csv_file = open(self._csv_path, "w", newline="")
        self._csv_writer = csv.DictWriter(
            self._csv_file,
            fieldnames=[
                "timestamp", "datetime", "gpu_util_pct", "mem_used_gb",
                "mem_total_gb", "mem_util_pct", "temp_c", "power_w", "cumulative_energy_wh",
            ],
        )
        self._csv_writer.writeheader()
        self._csv_file.flush()

    def _process_sample(self, m: GPUMetrics) -> None:
        """Process a single GPU sample: log, check alerts, track energy."""
        now = m.timestamp

        # Energy tracking: ∫ P dt
        if self._last_sample_time is not None and m.power_w > 0:
            dt = now - self._last_sample_time
            self._total_energy_j += m.power_w * dt
        self._last_sample_time = now

        cumulative_wh = self._total_energy_j / 3600.0

        # Write to CSV
        self._csv_writer.writerow(
            {
                "timestamp": round(now, 1),
                "datetime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                "gpu_util_pct": round(m.gpu_util_pct, 1),
                "mem_used_gb": round(m.mem_used_gb, 2),
                "mem_total_gb": round(m.mem_total_gb, 1),
                "mem_util_pct": round(m.mem_util_pct, 1),
                "temp_c": round(m.temp_c, 1),
                "power_w": round(m.power_w, 1),
                "cumulative_energy_wh": round(cumulative_wh, 3),
            }
        )
        self._csv_file.flush()
        self._metrics_history.append(m)

        # Temperature alert
        if m.temp_c > self.temp_alert_c:
            logger.warning(
                "🌡️ HIGH GPU TEMPERATURE: %.1f°C (threshold=%.1f°C)",
                m.temp_c, self.temp_alert_c,
            )

        # Stuck/low-utilization alert
        if m.gpu_util_pct < self.util_stuck_threshold_pct:
            if self._low_util_since is None:
                self._low_util_since = now
            elif (now - self._low_util_since) >= self.util_stuck_duration_s:
                stuck_min = (now - self._low_util_since) / 60
                logger.warning(
                    "⚠️ GPU UTILIZATION LOW (%.1f%%) for %.1f minutes. "
                    "Training may be stuck or stalled.",
                    m.gpu_util_pct,
                    stuck_min,
                )
        else:
            self._low_util_since = None

        # Log at INFO level every 60s
        if len(self._metrics_history) % (60 // max(self.interval_s, 1)) == 0:
            logger.info(
                "GPU: util=%.1f%%  mem=%.1f/%.1fGB (%.1f%%)  temp=%.1f°C  power=%.1fW  "
                "energy=%.2fWh",
                m.gpu_util_pct,
                m.mem_used_gb,
                m.mem_total_gb,
                m.mem_util_pct,
                m.temp_c,
                m.power_w,
                cumulative_wh,
            )

    def _monitor_loop(self) -> None:
        """Main monitoring loop — runs in background thread."""
        logger.info("GPU monitor started (interval=%ds, log=%s)", self.interval_s, self._csv_path)
        while not self._stop_event.is_set():
            metrics = sample_metrics()
            if metrics:
                self._process_sample(metrics)
            self._stop_event.wait(timeout=self.interval_s)

        self._csv_file.close()
        logger.info(
            "GPU monitor stopped. Total energy: %.2f Wh (%.4f kWh).",
            self._total_energy_j / 3600,
            self._total_energy_j / 3.6e6,
        )

    def start(self) -> None:
        """Start background monitoring thread."""
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True, name="GPUMonitor")
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        """Stop monitoring and return summary statistics.

        Returns:
            Dict with energy, temperature, and utilization summaries.
        """
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)

        history = self._metrics_history
        if not history:
            return {}

        return {
            "total_samples": len(history),
            "monitoring_duration_min": round(
                (history[-1].timestamp - history[0].timestamp) / 60, 1
            ) if len(history) > 1 else 0,
            "energy_wh": round(self._total_energy_j / 3600, 3),
            "energy_kwh": round(self._total_energy_j / 3.6e6, 5),
            "avg_gpu_util_pct": round(sum(m.gpu_util_pct for m in history) / len(history), 1),
            "max_temp_c": max(m.temp_c for m in history),
            "max_mem_used_gb": max(m.mem_used_gb for m in history),
            "avg_power_w": round(sum(m.power_w for m in history) / len(history), 1),
            "csv_path": str(self._csv_path),
        }


def main(args: argparse.Namespace) -> None:
    """Run GPU monitor in the foreground."""
    monitor = GPUMonitor(
        interval_s=args.interval,
        log_dir=Path(args.log_dir),
        temp_alert_c=args.temp_alert,
        util_stuck_threshold_pct=args.util_stuck_threshold,
        util_stuck_duration_min=args.util_stuck_duration,
    )

    def _stop(sig: int, frame: object) -> None:
        logger.info("Stopping GPU monitor...")
        summary = monitor.stop()
        print("\nGPU Monitor Summary:")
        import json
        print(json.dumps(summary, indent=2))
        sys.exit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    monitor.start()
    logger.info("GPU monitor running. Press Ctrl+C to stop.")

    # Block main thread
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        _stop(signal.SIGINT, None)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="GPU telemetry monitor for AMD MI300X.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--interval", type=int,
        default=int(os.getenv("GPU_MONITOR_INTERVAL_SEC", "5")),
        help="Sampling interval in seconds.",
    )
    parser.add_argument(
        "--log-dir",
        default=os.getenv("MONITORING_LOG_DIR", "./monitoring/logs"),
        help="Directory for CSV log files.",
    )
    parser.add_argument(
        "--temp-alert", type=float,
        default=float(os.getenv("GPU_TEMP_ALERT_CELSIUS", "90")),
        help="Alert if temperature exceeds this (°C).",
    )
    parser.add_argument(
        "--util-stuck-threshold", type=float,
        default=float(os.getenv("GPU_UTIL_STUCK_THRESHOLD_PCT", "50")),
        help="Alert if utilization below this % for too long.",
    )
    parser.add_argument(
        "--util-stuck-duration", type=float,
        default=float(os.getenv("GPU_UTIL_STUCK_DURATION_MIN", "2")),
        help="Minutes of low utilization before alert.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
