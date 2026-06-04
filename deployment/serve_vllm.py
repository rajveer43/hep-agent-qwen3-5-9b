"""
serve_vllm.py — Launch vLLM 0.17.1 OpenAI-compatible server on AMD MI300X (ROCm).

Provides health endpoint, Prometheus metrics, and configurable quantization.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)

HEALTH_ENDPOINT = "/health"
METRICS_ENDPOINT = "/metrics"
CHAT_ENDPOINT = "/v1/chat/completions"
MODELS_ENDPOINT = "/v1/models"


def _check_vllm_available() -> bool:
    """Check if vLLM is installed and importable."""
    try:
        import vllm
        logger.info("vLLM version: %s", vllm.__version__)
        return True
    except ImportError:
        return False


def _wait_for_server(host: str, port: int, timeout_s: int = 120) -> bool:
    """Poll the health endpoint until the server is ready.

    Args:
        host: Server hostname.
        port: Server port.
        timeout_s: Maximum seconds to wait.

    Returns:
        True if server became ready, False if timeout exceeded.
    """
    url = f"http://{host}:{port}{HEALTH_ENDPOINT}"
    deadline = time.time() + timeout_s
    logger.info("Waiting for vLLM server to be ready at %s (timeout=%ds)...", url, timeout_s)

    while time.time() < deadline:
        try:
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                logger.info("vLLM server is ready!")
                return True
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(2)

    logger.error("vLLM server did not become ready within %ds.", timeout_s)
    return False


def build_vllm_command(
    model: str,
    host: str,
    port: int,
    dtype: str,
    max_model_len: int,
    tensor_parallel_size: int,
    quantization: Optional[str],
    gpu_memory_utilization: float,
    enable_chunked_prefill: bool,
) -> list:
    """Build the vLLM server launch command.

    Args:
        model: Model path or HF ID.
        host: Host to bind.
        port: Port to listen on.
        dtype: Data type (bfloat16, float16, auto).
        max_model_len: Maximum context length.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        quantization: Optional quantization (awq, gptq, None).
        gpu_memory_utilization: Fraction of GPU memory to use.
        enable_chunked_prefill: Enable chunked prefill for long contexts.

    Returns:
        List of command tokens suitable for subprocess.
    """
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--host", host,
        "--port", str(port),
        "--dtype", dtype,
        "--max-model-len", str(max_model_len),
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--trust-remote-code",
        "--served-model-name", "hep-agent",
    ]

    if quantization:
        cmd += ["--quantization", quantization]

    if enable_chunked_prefill:
        cmd += ["--enable-chunked-prefill"]

    token = os.getenv("HF_TOKEN", "")
    if token:
        cmd += ["--hf-overrides", f"token={token}"]

    return cmd


def serve(args: argparse.Namespace) -> None:
    """Launch vLLM server and keep it running.

    Args:
        args: Parsed command-line arguments.
    """
    if not _check_vllm_available():
        logger.error(
            "vLLM not installed. Install with:\n"
            "  pip install vllm --extra-index-url https://download.pytorch.org/whl/rocm7.0"
        )
        sys.exit(1)

    model = args.model or os.getenv("HF_REPO_NAME", "hep-agent-qwen3.5-9b-mi300x")
    hf_username = os.getenv("HF_USERNAME", "")
    if "/" not in model and hf_username:
        model = f"{hf_username}/{model}"

    logger.info("=== Launching vLLM Server ===")
    logger.info("Model: %s", model)
    logger.info("Host: %s:%d", args.host, args.port)
    logger.info("dtype: %s  max_len: %d  tp_size: %d", args.dtype, args.max_model_len, args.tensor_parallel_size)

    cmd = build_vllm_command(
        model=model,
        host=args.host,
        port=args.port,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        quantization=args.quantization,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_chunked_prefill=args.enable_chunked_prefill,
    )
    logger.info("Command: %s", " ".join(cmd))

    env = os.environ.copy()
    # ROCm performance flags
    env.setdefault("HSA_OVERRIDE_GFX_VERSION", "9.4.2")
    env.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.8")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    proc = subprocess.Popen(cmd, env=env)
    logger.info("vLLM process started (PID=%d)", proc.pid)

    def _cleanup(signum: int, frame: object) -> None:
        logger.info("Signal %d received. Shutting down vLLM server (PID=%d)...", signum, proc.pid)
        proc.terminate()
        proc.wait(timeout=10)
        sys.exit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    # Wait for ready
    ready = _wait_for_server(args.host, args.port, timeout_s=180)
    if not ready:
        proc.terminate()
        sys.exit(1)

    # Log available models
    try:
        resp = requests.get(f"http://{args.host}:{args.port}{MODELS_ENDPOINT}", timeout=5)
        if resp.status_code == 200:
            models = [m["id"] for m in resp.json().get("data", [])]
            logger.info("Served models: %s", models)
    except Exception:
        pass

    logger.info(
        "Server ready. API: http://%s:%d%s",
        args.host,
        args.port,
        CHAT_ENDPOINT,
    )
    logger.info(
        "Health: http://%s:%d%s  |  Metrics: http://%s:%d%s",
        args.host, args.port, HEALTH_ENDPOINT,
        args.host, args.port, METRICS_ENDPOINT,
    )

    # Keep alive
    try:
        proc.wait()
    except KeyboardInterrupt:
        _cleanup(signal.SIGINT, None)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Launch vLLM OpenAI-compatible server for HEP-Agent on MI300X.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=None, help="Model path or HF repo ID.")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind.")
    parser.add_argument(
        "--port", type=int, default=int(os.getenv("VLLM_PORT", "8000")), help="Port."
    )
    parser.add_argument(
        "--dtype", default=os.getenv("VLLM_DTYPE", "bfloat16"),
        choices=["bfloat16", "float16", "auto"], help="Model data type."
    )
    parser.add_argument(
        "--max-model-len", type=int, default=int(os.getenv("VLLM_MAX_MODEL_LEN", "4096")),
        help="Maximum context length."
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int,
        default=int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1")),
        help="Number of GPUs for tensor parallelism.",
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=0.90,
        help="Fraction of GPU memory to use."
    )
    parser.add_argument(
        "--quantization", default=None, choices=[None, "awq", "gptq"],
        help="Optional quantization method.",
    )
    parser.add_argument(
        "--enable-chunked-prefill", action="store_true",
        help="Enable chunked prefill (better for long contexts).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    serve(args)
