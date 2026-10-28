"""Export a local PyTorch branch factory to ONNX and compare quantized runtime."""

from __future__ import annotations

import argparse
import importlib
import time
from pathlib import Path
from typing import Any

import numpy as np


def resolve_factory(spec: str):
    """Resolve package.module:factory without importing network-capable code."""
    module_name, object_name = spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), object_name)
    return factory() if callable(factory) else factory


def export_and_compare(
    model: Any,
    example_inputs: tuple[Any, ...],
    output_path: str | Path,
    quantized_path: str | Path,
    iterations: int = 20,
) -> dict[str, Any]:
    """Export, dynamically quantize, and benchmark an ONNX model."""
    try:
        import onnx
        import onnxruntime as ort
        import torch
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise RuntimeError("ONNX export requires torch, onnx, and onnxruntime.") from exc
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        sample_output = model(*example_inputs)
        output_count = len(sample_output) if isinstance(sample_output, (tuple, list)) else 1
        torch.onnx.export(
            model,
            example_inputs,
            str(destination),
            input_names=[f"input_{index}" for index in range(len(example_inputs))],
            output_names=[f"output_{index}" for index in range(output_count)],
            opset_version=17,
            dynamo=False,
        )
    onnx.checker.check_model(onnx.load(str(destination)))
    quantized = Path(quantized_path)
    quantize_dynamic(str(destination), str(quantized), weight_type=QuantType.QInt8)
    return {
        "onnx_size_mb": destination.stat().st_size / (1024.0 * 1024.0),
        "quantized_size_mb": quantized.stat().st_size / (1024.0 * 1024.0),
        "onnx_latency_ms": _ort_latency(destination, example_inputs, iterations),
        "quantized_latency_ms": _ort_latency(quantized, example_inputs, iterations),
    }


def _ort_latency(path: Path, inputs: tuple[Any, ...], iterations: int) -> float:
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [item.name for item in session.get_inputs()]
    values = {name: value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value) for name, value in zip(names, inputs)}
    for _ in range(min(3, iterations)):
        session.run(None, values)
    timings = []
    for _ in range(iterations):
        start = time.perf_counter()
        session.run(None, values)
        timings.append((time.perf_counter() - start) * 1000.0)
    return float(np.mean(timings))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and quantize a PyTorch model to ONNX.")
    parser.add_argument("--factory", required=True, help="package.module:factory returning torch.nn.Module")
    parser.add_argument("--example-shape", nargs="+", type=int, required=True, help="Single input shape, e.g. 1 3 224 224")
    parser.add_argument("--output", default="reports/model.onnx")
    parser.add_argument("--quantized-output", default="reports/model.quantized.onnx")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    import torch
    model = resolve_factory(args.factory)
    result = export_and_compare(
        model,
        (torch.zeros(tuple(args.example_shape), dtype=torch.float32),),
        args.output,
        args.quantized_output,
        args.iterations,
    )
    from scripts.reporting import write_csv, write_markdown
    rows = [{"model": args.factory, **result}]
    write_csv(Path(args.output_dir) / "onnx_comparison.csv", rows)
    write_markdown(Path(args.output_dir) / "onnx_comparison.md", "ONNX export and quantization", rows)


if __name__ == "__main__":
    main()
