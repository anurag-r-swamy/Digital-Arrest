"""Evaluation metrics, confusion matrices, and latency benchmarking."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from src.data.validators import INT_TO_LABEL, VALID_LABELS


@dataclass
class ModelEvaluationReport:
    model_name: str
    total_samples: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    roc_auc: Optional[float]
    confusion_matrix: List[List[int]]
    class_metrics: Dict[str, Dict[str, float]]
    average_latency_ms: float
    hardware: str
    timestamp: str


class ModelEvaluator:
    """Computes comprehensive classification metrics on held-out test data."""

    @staticmethod
    def evaluate(
        y_true: List[int],
        y_pred: List[int],
        y_probs: Optional[np.ndarray] = None,
        latencies_ms: Optional[List[float]] = None,
        model_name: str = "Model",
    ) -> ModelEvaluationReport:
        n_classes = len(VALID_LABELS)
        cm = np.zeros((n_classes, n_classes), dtype=int)
        for t, p in zip(y_true, y_pred):
            if 0 <= t < n_classes and 0 <= p < n_classes:
                cm[t, p] += 1

        total = len(y_true)
        if total == 0:
            return ModelEvaluationReport(
                model_name=model_name,
                total_samples=0,
                accuracy=0.0,
                macro_precision=0.0,
                macro_recall=0.0,
                macro_f1=0.0,
                roc_auc=None,
                confusion_matrix=cm.tolist(),
                class_metrics={},
                average_latency_ms=0.0,
                hardware=platform.platform(),
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )

        correct = int(np.trace(cm))
        accuracy = float(correct) / total

        class_metrics = {}
        precisions = []
        recalls = []
        f1s = []

        for c_idx in range(n_classes):
            c_name = INT_TO_LABEL[c_idx]
            tp = float(cm[c_idx, c_idx])
            fp = float(np.sum(cm[:, c_idx]) - tp)
            fn = float(np.sum(cm[c_idx, :]) - tp)
            tn = float(total - (tp + fp + fn))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            class_metrics[c_name] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

        macro_p = float(np.mean(precisions))
        macro_r = float(np.mean(recalls))
        macro_f1 = float(np.mean(f1s))

        # ROC-AUC calculation (One-vs-Rest) if probabilities are provided and multiple classes exist
        roc_auc_val: Optional[float] = None
        if y_probs is not None and len(np.unique(y_true)) > 1:
            try:
                # Basic multi-class trapezoidal ROC-AUC
                aucs = []
                for c in range(n_classes):
                    binary_true = (np.array(y_true) == c).astype(int)
                    if len(np.unique(binary_true)) == 2:
                        scores = y_probs[:, c]
                        # Sort by scores
                        desc_idx = np.argsort(scores)[::-1]
                        sorted_true = binary_true[desc_idx]
                        n_pos = np.sum(binary_true)
                        n_neg = len(binary_true) - n_pos
                        if n_pos > 0 and n_neg > 0:
                            tp_cum = np.cumsum(sorted_true)
                            fp_cum = np.cumsum(1 - sorted_true)
                            tpr = tp_cum / n_pos
                            fpr = fp_cum / n_neg
                            auc_c = np.trapz(tpr, fpr)
                            aucs.append(abs(auc_c))
                if aucs:
                    roc_auc_val = float(np.mean(aucs))
            except Exception:
                roc_auc_val = None

        avg_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

        return ModelEvaluationReport(
            model_name=model_name,
            total_samples=total,
            accuracy=accuracy,
            macro_precision=macro_p,
            macro_recall=macro_r,
            macro_f1=macro_f1,
            roc_auc=roc_auc_val,
            confusion_matrix=cm.tolist(),
            class_metrics=class_metrics,
            average_latency_ms=avg_lat,
            hardware=f"{platform.system()} {platform.release()} ({gpu_info})",
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
