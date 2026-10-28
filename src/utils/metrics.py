"""Small metric helpers with scikit-learn-compatible inputs."""

from typing import Any

import numpy as np


def classification_metrics(y_true: Any, y_pred: Any, y_score: Any | None = None) -> dict[str, float]:
    """Return accuracy, precision, recall, F1, and optional ROC-AUC."""
    try:
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required to calculate classification metrics.") from exc

    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0, average="weighted")),
        "recall": float(recall_score(y_true, y_pred, zero_division=0, average="weighted")),
        "f1": float(f1_score(y_true, y_pred, zero_division=0, average="weighted")),
    }
    if y_score is not None:
        try:
            result["auc"] = float(roc_auc_score(y_true, y_score, multi_class="ovr"))
        except ValueError:
            result["auc"] = float("nan")
    return result


def make_confusion_matrix(y_true: Any, y_pred: Any, labels: list[Any] | None = None) -> np.ndarray:
    """Build a confusion matrix with stable optional class ordering."""
    try:
        from sklearn.metrics import confusion_matrix
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required to calculate a confusion matrix.") from exc

    return confusion_matrix(y_true, y_pred, labels=labels)
