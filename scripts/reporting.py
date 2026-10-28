"""Shared report and classification-metric helpers for evaluation scripts."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable


def binary_metrics(y_true: Iterable[Any], y_score: Iterable[Any], threshold: float = 0.5) -> dict[str, Any]:
    """Calculate classification metrics, confusion counts, and false-positive rate."""
    truth = [int(float(value) >= 0.5) for value in y_true]
    scores = [float(value) for value in y_score]
    predicted = [int(value >= threshold) for value in scores]
    tp = sum(actual == 1 and pred == 1 for actual, pred in zip(truth, predicted))
    tn = sum(actual == 0 and pred == 0 for actual, pred in zip(truth, predicted))
    fp = sum(actual == 0 and pred == 1 for actual, pred in zip(truth, predicted))
    fn = sum(actual == 1 and pred == 0 for actual, pred in zip(truth, predicted))
    accuracy = (tp + tn) / max(1, len(truth))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    fpr = fp / max(1, fp + tn)
    auc = _auc(truth, scores)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "false_positive_rate": fpr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "n": len(truth),
    }


def _auc(truth: list[int], scores: list[float]) -> float:
    if len(set(truth)) < 2:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    positives = sum(truth)
    negatives = len(truth) - positives
    rank_sum = sum(rank + 1 for rank, index in enumerate(order) if truth[index] == 1)
    return (rank_sum - positives * (positives + 1) / 2.0) / max(1, positives * negatives)


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write tabular rows to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: str | Path, title: str, rows: list[dict[str, Any]]) -> None:
    """Write tabular rows to a compact Markdown report."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        handle.write(f"# {title}\n\n")
        if not rows:
            handle.write("No results.\n")
            return
        columns = list(rows[0])
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in rows:
            values = [str(row.get(column, "")) for column in columns]
            handle.write("| " + " | ".join(values) + " |\n")


def format_value(value: Any) -> Any:
    """Format non-finite floats for portable CSV/Markdown output."""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value
