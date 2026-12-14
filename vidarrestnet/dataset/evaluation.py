"""Evaluation metrics, confusion matrix calculation, and latency benchmarking."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from vidarrestnet.config import RiskLevel


@dataclass
class EvaluationMetrics:
    total_samples: int
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    false_positive_rate: float
    false_negative_rate: float
    class_metrics: Dict[str, Dict[str, float]]
    confusion_matrix: List[List[int]]
    average_latency_ms: float
    hardware_info: str
    notes: str = ""


class ModelEvaluator:
    """Computes rigorous classification metrics and inference latency benchmarks."""

    CLASSES = [RiskLevel.LOW.value, RiskLevel.MODERATE.value, RiskLevel.HIGH.value, RiskLevel.CRITICAL.value]

    @staticmethod
    def get_hardware_summary() -> str:
        cpu = platform.processor() or platform.machine()
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU only)"
        return f"OS: {platform.system()} {platform.release()} | CPU: {cpu} | GPU: {gpu_name}"

    @classmethod
    def evaluate_predictions(
        cls,
        y_true: List[int],
        y_pred: List[int],
        latencies_ms: Optional[List[float]] = None,
    ) -> EvaluationMetrics:
        """Computes confusion matrix, precision, recall, F1, FPR, FNR across the 4 risk classes."""
        n_classes = len(cls.CLASSES)
        cm = np.zeros((n_classes, n_classes), dtype=int)
        for t, p in zip(y_true, y_pred):
            if 0 <= t < n_classes and 0 <= p < n_classes:
                cm[t, p] += 1

        total = len(y_true)
        if total == 0:
            return EvaluationMetrics(
                total_samples=0,
                accuracy=0.0,
                precision_macro=0.0,
                recall_macro=0.0,
                f1_macro=0.0,
                false_positive_rate=0.0,
                false_negative_rate=0.0,
                class_metrics={},
                confusion_matrix=cm.tolist(),
                average_latency_ms=0.0,
                hardware_info=cls.get_hardware_summary(),
                notes="No samples provided for evaluation.",
            )

        correct = int(np.trace(cm))
        accuracy = float(correct) / total

        class_metrics = {}
        precisions = []
        recalls = []
        f1s = []

        for c_idx, c_name in enumerate(cls.CLASSES):
            tp = float(cm[c_idx, c_idx])
            fp = float(np.sum(cm[:, c_idx]) - tp)
            fn = float(np.sum(cm[c_idx, :]) - tp)
            tn = float(total - (tp + fp + fn))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

            class_metrics[c_name] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "fpr": fpr,
                "fnr": fnr,
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }

            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

        # Macro averages
        p_macro = float(np.mean(precisions))
        r_macro = float(np.mean(recalls))
        f1_macro = float(np.mean(f1s))

        # Binary scam detection perspective (Low/Mod vs High/Critical)
        # Positive = High (2) or Critical (3)
        actual_pos = [1 if y in (2, 3) else 0 for y in y_true]
        pred_pos = [1 if y in (2, 3) else 0 for y in y_pred]

        bin_tp = sum(1 for a, p in zip(actual_pos, pred_pos) if a == 1 and p == 1)
        bin_fp = sum(1 for a, p in zip(actual_pos, pred_pos) if a == 0 and p == 1)
        bin_fn = sum(1 for a, p in zip(actual_pos, pred_pos) if a == 1 and p == 0)
        bin_tn = sum(1 for a, p in zip(actual_pos, pred_pos) if a == 0 and p == 0)

        overall_fpr = bin_fp / (bin_fp + bin_tn) if (bin_fp + bin_tn) > 0 else 0.0
        overall_fnr = bin_fn / (bin_fn + bin_tp) if (bin_fn + bin_tp) > 0 else 0.0

        avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0

        return EvaluationMetrics(
            total_samples=total,
            accuracy=accuracy,
            precision_macro=p_macro,
            recall_macro=r_macro,
            f1_macro=f1_macro,
            false_positive_rate=overall_fpr,
            false_negative_rate=overall_fnr,
            class_metrics=class_metrics,
            confusion_matrix=cm.tolist(),
            average_latency_ms=avg_lat,
            hardware_info=cls.get_hardware_summary(),
        )
