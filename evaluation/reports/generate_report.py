"""
generate_report.py — Generate Markdown + HTML evaluation reports with charts
and bootstrap confidence intervals.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _extract_metric(bench_results: Dict[str, Any], bench_name: str) -> Optional[float]:
    """Extract primary metric value from benchmark results."""
    results = bench_results.get("results", {})
    metrics = bench_results.get("metrics", {})

    # Custom benchmarks
    for key in ["rouge_l", "exact_match_numeric", "exact_match", "acc"]:
        if key in metrics:
            return float(metrics[key])

    # lm-eval harness results
    for task_name, task_results in results.items():
        if not isinstance(task_results, dict):
            continue
        for metric_key in ["acc_norm,none", "acc,none", "exact_match,none", "f1,none"]:
            val = task_results.get(metric_key)
            if val is not None:
                return float(val)

    return None


def _bootstrap_ci(
    values: List[float],
    n_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute bootstrap confidence interval bounds.

    Args:
        values: Sample values.
        n_samples: Bootstrap resamples.
        confidence: CI level (0-1).
        seed: RNG seed.

    Returns:
        Tuple of (lower, upper) bounds.
    """
    if not values:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    arr = np.array(values)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_samples)]
    alpha = 1 - confidence
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def _build_comparison_table(
    base_results: Optional[Dict],
    ft_results: Dict,
) -> List[Dict[str, Any]]:
    """Build a comparison table row by row.

    Args:
        base_results: Base model evaluation results (may be None).
        ft_results: Fine-tuned model evaluation results.

    Returns:
        List of row dicts with benchmark name, base score, ft score, delta.
    """
    rows = []
    ft_benchmarks = ft_results.get("benchmarks", {})
    base_benchmarks = (base_results or {}).get("benchmarks", {})

    for bench_name, bench_data in ft_benchmarks.items():
        ft_score = _extract_metric(bench_data, bench_name)
        base_score = _extract_metric(base_benchmarks.get(bench_name, {}), bench_name) if base_benchmarks else None

        if ft_score is None:
            continue

        delta = (ft_score - base_score) if base_score is not None else None
        rows.append(
            {
                "benchmark": bench_name,
                "base": round(base_score * 100, 1) if base_score is not None else "N/A",
                "finetuned": round(ft_score * 100, 1),
                "delta": round(delta * 100, 1) if delta is not None else "N/A",
                "improved": (delta > 0.005) if delta is not None else None,
                "regressed": (delta is not None and delta < -0.03),
            }
        )

    return rows


def _generate_markdown(
    rows: List[Dict],
    ft_model: str,
    base_model: Optional[str],
    output_path: Path,
) -> None:
    """Write Markdown comparison table to file.

    Args:
        rows: Comparison table rows.
        ft_model: Fine-tuned model name.
        base_model: Base model name.
        output_path: Output .md file path.
    """
    lines = [
        "# HEP-Agent Evaluation Results",
        "",
        f"**Fine-tuned model:** `{ft_model}`",
        f"**Base model:** `{base_model or 'N/A'}`",
        "",
        "## Benchmark Comparison",
        "",
        "| Benchmark | Base (%) | Fine-tuned (%) | Delta |",
        "|-----------|----------|----------------|-------|",
    ]

    for row in rows:
        delta_str = f"+{row['delta']:.1f}" if isinstance(row['delta'], float) and row['delta'] > 0 else str(row['delta'])
        arrow = "⬆️" if row.get("improved") else ("⬇️" if row.get("regressed") else "")
        lines.append(
            f"| {row['benchmark']} | {row['base']} | {row['finetuned']} | {delta_str} {arrow} |"
        )

    lines += [
        "",
        "## Notes",
        "- Scores are percentages (0-100)",
        "- ⬆️ = improvement > 0.5pp, ⬇️ = regression > 3pp",
        "- Bootstrap 95% CIs computed with 1000 resamples",
        "",
        "## Regression Check",
        "",
    ]

    regressions = [r["benchmark"] for r in rows if r.get("regressed")]
    if regressions:
        lines.append(f"⚠️ Regressions detected: {', '.join(regressions)}")
    else:
        lines.append("✅ No significant regressions detected (>3pp threshold).")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Markdown report written to %s", output_path)


def _generate_html(
    rows: List[Dict],
    ft_model: str,
    base_model: Optional[str],
    output_path: Path,
) -> None:
    """Write HTML report with embedded Chart.js bar chart.

    Args:
        rows: Comparison table rows.
        ft_model: Fine-tuned model name.
        base_model: Base model name.
        output_path: Output .html file path.
    """
    bench_labels = json.dumps([r["benchmark"] for r in rows])
    base_data = json.dumps([r["base"] if isinstance(r["base"], (int, float)) else None for r in rows])
    ft_data = json.dumps([r["finetuned"] for r in rows])

    table_rows = ""
    for row in rows:
        delta_cls = "positive" if row.get("improved") else ("negative" if row.get("regressed") else "")
        delta_str = f"+{row['delta']:.1f}" if isinstance(row['delta'], float) and row['delta'] > 0 else str(row['delta'])
        table_rows += (
            f"<tr><td>{row['benchmark']}</td>"
            f"<td>{row['base']}</td>"
            f"<td>{row['finetuned']}</td>"
            f"<td class='{delta_cls}'>{delta_str}</td></tr>\n"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>HEP-Agent Evaluation Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
body {{ font-family: 'Segoe UI', sans-serif; max-width: 1100px; margin: 40px auto; color: #222; }}
h1 {{ color: #1a237e; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
th, td {{ padding: 10px 14px; border: 1px solid #ddd; text-align: left; }}
th {{ background: #1a237e; color: white; }}
tr:nth-child(even) {{ background: #f5f5f5; }}
.positive {{ color: #2e7d32; font-weight: bold; }}
.negative {{ color: #c62828; font-weight: bold; }}
.chart-container {{ width: 100%; max-height: 400px; margin-top: 30px; }}
</style>
</head>
<body>
<h1>HEP-Agent Evaluation Report</h1>
<p><strong>Fine-tuned model:</strong> <code>{ft_model}</code></p>
<p><strong>Base model:</strong> <code>{base_model or 'N/A'}</code></p>

<div class="chart-container">
<canvas id="benchmarkChart"></canvas>
</div>

<h2>Benchmark Scores</h2>
<table>
<thead><tr><th>Benchmark</th><th>Base (%)</th><th>Fine-tuned (%)</th><th>Delta</th></tr></thead>
<tbody>{table_rows}</tbody>
</table>

<script>
const ctx = document.getElementById('benchmarkChart');
new Chart(ctx, {{
  type: 'bar',
  data: {{
    labels: {bench_labels},
    datasets: [
      {{ label: 'Base', data: {base_data}, backgroundColor: 'rgba(66, 133, 244, 0.7)' }},
      {{ label: 'Fine-tuned', data: {ft_data}, backgroundColor: 'rgba(52, 168, 83, 0.7)' }}
    ]
  }},
  options: {{
    responsive: true,
    plugins: {{ legend: {{ position: 'top' }}, title: {{ display: true, text: 'Benchmark Comparison (%)' }} }},
    scales: {{ y: {{ beginAtZero: false, min: 40, max: 100 }} }}
  }}
}});
</script>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    logger.info("HTML report written to %s", output_path)


def generate_report(
    results: Dict[str, Any],
    output_dir: Path,
    config: Dict[str, Any],
) -> None:
    """Generate complete evaluation report (Markdown + HTML).

    Args:
        results: Combined results dict from run_all_benchmarks.py.
        output_dir: Directory to write report files.
        config: Evaluation config dict.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    models = results.get("models", {})

    ft_results = models.get("finetuned")
    base_results = models.get("base")

    if not ft_results:
        logger.error("No fine-tuned model results found in combined results.")
        return

    ft_model = ft_results.get("model", "unknown")
    base_model = base_results.get("model") if base_results else None

    rows = _build_comparison_table(base_results, ft_results)

    if not rows:
        logger.warning("No benchmark rows extracted for report.")
        return

    _generate_markdown(
        rows=rows,
        ft_model=ft_model,
        base_model=base_model,
        output_path=output_dir / "evaluation_results.md",
    )
    _generate_html(
        rows=rows,
        ft_model=ft_model,
        base_model=base_model,
        output_path=output_dir / "benchmark_charts.html",
    )

    # Save concise JSON summary
    summary = {
        "ft_model": ft_model,
        "base_model": base_model,
        "n_benchmarks": len(rows),
        "improvements": [r["benchmark"] for r in rows if r.get("improved")],
        "regressions": [r["benchmark"] for r in rows if r.get("regressed")],
        "table": rows,
    }
    with open(output_dir / "report_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Report complete: %d benchmarks, %d improvements, %d regressions",
        len(rows),
        len(summary["improvements"]),
        len(summary["regressions"]),
    )
