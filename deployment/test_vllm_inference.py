"""
test_vllm_inference.py — End-to-end vLLM inference benchmark.

Downloads fresh from HF Hub, starts vLLM server, runs HEP-QA benchmark
via OpenAI-compatible API, and measures latency + throughput.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

# HEP-QA test questions for latency benchmark
BENCHMARK_QUESTIONS = [
    "What is the invariant mass of two photons with E=62.5 GeV each, traveling back-to-back?",
    "Explain the difference between the ECAL and HCAL in the CMS detector.",
    "How does b-tagging work at the LHC?",
    "What is the mean lifetime of the muon and how was it measured?",
    "Derive the momentum of daughter particles in Z → e+e- decay at rest.",
    "What is pseudorapidity η and why is it useful at hadron colliders?",
    "Explain the role of the Higgs field in giving masses to W and Z bosons.",
    "What is the total inelastic proton-proton cross-section at 13 TeV?",
    "How does the CMS trigger system reduce the 40 MHz collision rate for storage?",
    "What is the branching ratio of H → γγ and why is it experimentally important?",
]


def _start_vllm_server(
    model: str,
    port: int,
    max_model_len: int = 4096,
) -> subprocess.Popen:
    """Start vLLM server as subprocess.

    Args:
        model: Model path or HF ID.
        port: Port to bind.
        max_model_len: Maximum context length.

    Returns:
        Running subprocess.
    """
    cmd = [
        sys.executable, str(Path(__file__).parent / "serve_vllm.py"),
        "--model", model,
        "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--dtype", "bfloat16",
    ]
    env = os.environ.copy()
    env.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    proc = subprocess.Popen(cmd, env=env)
    logger.info("vLLM server started (PID=%d)", proc.pid)
    return proc


def _wait_ready(host: str, port: int, timeout: int = 180) -> bool:
    """Wait for vLLM server health endpoint to respond."""
    deadline = time.time() + timeout
    url = f"http://{host}:{port}/health"
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=3).status_code == 200:
                return True
        except requests.ConnectionError:
            pass
        time.sleep(2)
    return False


def _measure_request(
    client: OpenAI,
    model: str,
    question: str,
    max_tokens: int = 300,
) -> Tuple[str, float, float, int]:
    """Send one chat request and measure latency metrics.

    Args:
        client: OpenAI client pointing to vLLM server.
        model: Model name.
        question: User question.
        max_tokens: Max output tokens.

    Returns:
        Tuple of (response_text, ttft_seconds, total_seconds, output_tokens).
    """
    t_start = time.perf_counter()
    first_token_time = None

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are an expert particle physicist. Be concise and accurate.",
            },
            {"role": "user", "content": question},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
    )

    full_text = ""
    for chunk in response:
        if first_token_time is None and chunk.choices[0].delta.content:
            first_token_time = time.perf_counter()
        content = chunk.choices[0].delta.content or ""
        full_text += content

    t_end = time.perf_counter()
    ttft = (first_token_time - t_start) if first_token_time else (t_end - t_start)
    total = t_end - t_start
    output_tokens = len(full_text.split())  # Approximate

    return full_text, ttft, total, output_tokens


def run_inference_benchmark(
    host: str,
    port: int,
    model: str = "hep-agent",
    n_warmup: int = 2,
) -> Dict[str, Any]:
    """Run full inference benchmark against the vLLM server.

    Args:
        host: Server hostname.
        port: Server port.
        model: Model name to use in requests.
        n_warmup: Number of warmup requests before measuring.

    Returns:
        Benchmark results dict.
    """
    client = OpenAI(
        api_key="EMPTY",
        base_url=f"http://{host}:{port}/v1",
    )

    # Warmup
    logger.info("Running %d warmup requests...", n_warmup)
    for q in BENCHMARK_QUESTIONS[:n_warmup]:
        try:
            _measure_request(client, model, q)
        except Exception as e:
            logger.warning("Warmup failed: %s", e)

    # Benchmark
    logger.info("Running %d benchmark requests...", len(BENCHMARK_QUESTIONS))
    ttft_list: List[float] = []
    total_list: List[float] = []
    throughput_list: List[float] = []
    results_per_q = []

    for i, question in enumerate(BENCHMARK_QUESTIONS):
        try:
            text, ttft, total, n_tokens = _measure_request(client, model, question)
            throughput = n_tokens / total if total > 0 else 0.0

            ttft_list.append(ttft)
            total_list.append(total)
            throughput_list.append(throughput)

            results_per_q.append(
                {
                    "question": question[:80],
                    "response_excerpt": text[:200],
                    "ttft_s": round(ttft, 3),
                    "total_s": round(total, 3),
                    "approx_tokens": n_tokens,
                    "throughput_tok_s": round(throughput, 1),
                }
            )
            logger.info(
                "Q%d: TTFT=%.3fs  total=%.3fs  ~%d tok  %.1f tok/s",
                i + 1, ttft, total, n_tokens, throughput,
            )
        except Exception as e:
            logger.error("Request %d failed: %s", i + 1, e)

    if not total_list:
        return {"error": "All requests failed"}

    def percentile(lst: List[float], p: float) -> float:
        return sorted(lst)[int(len(lst) * p / 100)]

    return {
        "n_requests": len(BENCHMARK_QUESTIONS),
        "n_successful": len(total_list),
        "latency": {
            "ttft_p50_s": round(percentile(ttft_list, 50), 3),
            "ttft_p95_s": round(percentile(ttft_list, 95), 3),
            "ttft_p99_s": round(percentile(ttft_list, 99), 3),
            "total_p50_s": round(percentile(total_list, 50), 3),
            "total_p95_s": round(percentile(total_list, 95), 3),
            "total_p99_s": round(percentile(total_list, 99), 3),
            "mean_total_s": round(statistics.mean(total_list), 3),
        },
        "throughput": {
            "mean_tok_per_s": round(statistics.mean(throughput_list), 1),
            "max_tok_per_s": round(max(throughput_list), 1),
        },
        "per_question": results_per_q,
    }


def main(args: argparse.Namespace) -> None:
    """Main vLLM inference test entry point."""
    port = args.port or int(os.getenv("VLLM_PORT", "8000"))
    host = args.host

    # Optionally start server
    proc = None
    if not args.external_server:
        model_path = args.model
        if not model_path:
            username = os.getenv("HF_USERNAME", "")
            repo_name = os.getenv("HF_REPO_NAME", "hep-agent-qwen3.5-9b-mi300x")
            model_path = f"{username}/{repo_name}" if username else repo_name

        proc = _start_vllm_server(model_path, port)
        if not _wait_ready(host, port, timeout=180):
            proc.terminate()
            logger.error("vLLM server failed to start.")
            sys.exit(1)

    try:
        logger.info("=== Running vLLM Inference Benchmark ===")
        results = run_inference_benchmark(host=host, port=port)

        print("\n=== vLLM Inference Benchmark Results ===")
        print(json.dumps(results.get("latency", {}), indent=2))
        print("\nThroughput:")
        print(json.dumps(results.get("throughput", {}), indent=2))
        print(f"\nSuccessful requests: {results.get('n_successful')}/{results.get('n_requests')}")

        # Save results
        output_path = Path(args.output) if args.output else Path("evaluation/results/vllm_benchmark.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to %s", output_path)

    finally:
        if proc:
            logger.info("Stopping vLLM server...")
            proc.terminate()
            proc.wait(timeout=10)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end vLLM inference benchmark for HEP-Agent.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=None, help="Model path or HF ID.")
    parser.add_argument("--host", default="localhost", help="vLLM server host.")
    parser.add_argument("--port", type=int, default=None, help="vLLM server port.")
    parser.add_argument(
        "--external-server",
        action="store_true",
        help="Assume server is already running (don't start one).",
    )
    parser.add_argument("--output", default=None, help="Output JSON path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
