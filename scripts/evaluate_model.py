"""Evaluation script computing confusion matrix, classification metrics, and latency."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch

from vidarrestnet.config import RiskLevel, default_config
from vidarrestnet.dataset.evaluation import ModelEvaluator
from vidarrestnet.dataset.loaders import MultimodalDataset
from vidarrestnet.dataset.manifest import ManifestManager
from vidarrestnet.demo.scenarios import DEMO_SCENARIOS, generate_synthetic_media
from vidarrestnet.models.engine import DetectionEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_model")


def evaluate_dataset(manifest_path: str, checkpoint_path: Optional[str] = None) -> None:
    manifest_p = Path(manifest_path)
    if not manifest_p.exists():
        logger.error(f"Dataset manifest does not exist at '{manifest_path}'.")
        return

    samples = ManifestManager.load_manifest(manifest_p)
    dataset = MultimodalDataset(samples, base_dir=manifest_p.parent)

    engine = DetectionEngine(default_config)
    if checkpoint_path and Path(checkpoint_path).exists():
        engine.fusion_manager.load_weights(checkpoint_path)

    y_true: List[int] = []
    y_pred: List[int] = []
    latencies: List[float] = []

    risk_map = {
        RiskLevel.LOW: 0,
        RiskLevel.MODERATE: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3,
        RiskLevel.INCONCLUSIVE: 0,
    }

    for s in samples:
        t0 = time.time()
        res = engine.analyze(transcript_text=s.transcript_text)
        latencies.append((time.time() - t0) * 1000.0)

        true_idx = risk_map.get(RiskLevel(s.label.upper()), 0)
        pred_idx = risk_map.get(res.risk_level, 0)

        y_true.append(true_idx)
        y_pred.append(pred_idx)

    metrics = ModelEvaluator.evaluate_predictions(y_true, y_pred, latencies)
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)
    print(f"Hardware: {metrics.hardware_info}")
    print(f"Total Samples: {metrics.total_samples}")
    print(f"Accuracy: {metrics.accuracy:.4f}")
    print(f"Macro F1 Score: {metrics.f1_macro:.4f}")
    print(f"Macro Precision: {metrics.precision_macro:.4f}")
    print(f"Macro Recall: {metrics.recall_macro:.4f}")
    print(f"False Positive Rate: {metrics.false_positive_rate:.4f}")
    print(f"False Negative Rate: {metrics.false_negative_rate:.4f}")
    print(f"Average Inference Latency: {metrics.average_latency_ms:.2f} ms")
    print("\nConfusion Matrix (Rows: True, Cols: Pred [Low, Mod, High, Crit]):")
    for row in metrics.confusion_matrix:
        print(f"  {row}")
    print("=" * 60)


def evaluate_synthetic_benchmarks() -> None:
    """Evaluates the built-in synthetic scenarios without requiring external datasets."""
    print("\nEvaluating Synthetic Baseline Scenarios (8 standard test vectors)...")
    engine = DetectionEngine(default_config)

    y_true: List[int] = []
    y_pred: List[int] = []
    latencies: List[float] = []

    risk_map = {
        RiskLevel.LOW: 0,
        RiskLevel.MODERATE: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3,
        RiskLevel.INCONCLUSIVE: 0,
    }

    for s in DEMO_SCENARIOS:
        frame, audio = generate_synthetic_media(s)
        t0 = time.time()
        res = engine.analyze(transcript_text=s.transcript, video_frame=frame, audio_buffer=audio)
        latencies.append((time.time() - t0) * 1000.0)

        y_true.append(risk_map[s.expected_risk])
        y_pred.append(risk_map[res.risk_level])

    metrics = ModelEvaluator.evaluate_predictions(y_true, y_pred, latencies)
    print("Hardware:", metrics.hardware_info)
    print(f"Accuracy: {metrics.accuracy:.2f}")
    print(f"Macro F1: {metrics.f1_macro:.2f}")
    print(f"Avg Latency: {metrics.average_latency_ms:.2f} ms")
    print("Confusion Matrix (Low, Mod, High, Crit):")
    for row in metrics.confusion_matrix:
        print(f"  {row}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate VidArrestNet Detection Models")
    parser.add_argument("--manifest", type=str, default=None, help="Path to manifest.json")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained model checkpoint")
    args = parser.parse_args()

    if args.manifest:
        evaluate_dataset(args.manifest, args.checkpoint)
    else:
        evaluate_synthetic_benchmarks()
