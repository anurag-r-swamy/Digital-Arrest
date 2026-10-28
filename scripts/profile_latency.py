"""Profile branch/end-to-end latency, FPS, memory, and model size.

Use ``--callable package.module:function`` for a local inference callable that
accepts one object. The default callable is a deterministic local benchmark.
"""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

from scripts.reporting import write_csv, write_markdown


def resolve_callable(spec: str | None) -> Callable[[Any], Any]:
    """Resolve a local module:function callable without network access."""
    if not spec:
        return lambda payload: payload
    module_name, function_name = spec.split(":", 1)
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError(f"Callable spec is not callable: {spec}")
    return function


def profile_callable(function: Callable[[Any], Any], payload: Any, iterations: int) -> dict[str, float]:
    """Measure latency, FPS, peak Python memory, and optional output size."""
    warmup = min(3, iterations)
    for _ in range(warmup):
        function(payload)
    timings: list[float] = []
    tracemalloc.start()
    for _ in range(iterations):
        start = time.perf_counter()
        function(payload)
        timings.append((time.perf_counter() - start) * 1000.0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mean_ms = statistics.mean(timings)
    return {
        "iterations": iterations,
        "mean_latency_ms": mean_ms,
        "p95_latency_ms": sorted(timings)[max(0, int(len(timings) * 0.95) - 1)],
        "fps": 1000.0 / max(mean_ms, 1e-9),
        "peak_python_memory_mb": peak / (1024.0 * 1024.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile local branch or pipeline callable.")
    parser.add_argument("--callable", default=None, help="package.module:function")
    parser.add_argument("--input-json", default="{}", help="JSON payload passed to callable")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--model-path", default="", help="Optional checkpoint/model file to size")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    payload = json.loads(args.input_json)
    metrics = profile_callable(resolve_callable(args.callable), payload, args.iterations)
    metrics["model_size_mb"] = Path(args.model_path).stat().st_size / (1024.0 * 1024.0) if args.model_path and Path(args.model_path).exists() else ""
    rows = [{"component": args.callable or "local_identity", **metrics}]
    write_csv(Path(args.output_dir) / "latency_profile.csv", rows)
    write_markdown(Path(args.output_dir) / "latency_profile.md", "Latency and resource profile", rows)


if __name__ == "__main__":
    main()
