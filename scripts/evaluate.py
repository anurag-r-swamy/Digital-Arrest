"""Evaluate branch/fused scores, rule-layer false positives, and confusion matrices.

Input CSV columns:
``y_true`` plus one or more score columns (``acoustic``, ``semantic``,
``visual``, ``fused``). Optional modality score columns are used to apply the
two-modality High-risk rule.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from src.fusion.rules import high_risk_requires_agreement
from scripts.reporting import binary_metrics, format_value, write_csv, write_markdown


def evaluate_rows(rows: list[dict[str, str]], threshold: float = 0.5, high_threshold: float = 0.75, minimum_modalities: int = 2) -> list[dict[str, Any]]:
    """Calculate per-branch and fused metrics, with and without rule gating."""
    if not rows:
        raise ValueError("Evaluation CSV is empty.")
    if "y_true" not in rows[0]:
        raise ValueError("Evaluation CSV requires a y_true column.")
    excluded = {"y_true", "timestamp", "skin_tone", "gender", "accent"}
    score_columns = [column for column in rows[0] if column not in excluded]
    modality_columns = [column for column in ("acoustic", "semantic", "visual") if column in score_columns]
    results: list[dict[str, Any]] = []
    truth = [row["y_true"] for row in rows]
    for column in score_columns:
        metrics = binary_metrics(truth, [row[column] for row in rows], threshold)
        results.append({"system": column, "rule_layer": "without_rule", **{key: format_value(value) for key, value in metrics.items()}})
    if modality_columns:
        gated_scores: list[float] = []
        for row in rows:
            scores = {name: float(row[name]) for name in modality_columns}
            fused = float(row.get("fused", sum(scores.values()) / len(scores)))
            agreement = high_risk_requires_agreement(scores, high_threshold, minimum_modalities)
            gated_scores.append(fused if agreement else min(fused, high_threshold - 1e-6))
        metrics = binary_metrics(truth, gated_scores, threshold)
        results.append({"system": "fused", "rule_layer": "with_two_modality_rule", **{key: format_value(value) for key, value in metrics.items()}})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate branch and fused risk scores.")
    parser.add_argument("--input", default="reports/evaluation_input.csv")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--high-threshold", type=float, default=0.75)
    parser.add_argument("--minimum-modalities", type=int, default=2)
    args = parser.parse_args()
    with Path(args.input).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    results = evaluate_rows(rows, args.threshold, args.high_threshold, args.minimum_modalities)
    write_csv(Path(args.output_dir) / "evaluation_metrics.csv", results)
    write_markdown(Path(args.output_dir) / "evaluation_metrics.md", "Evaluation metrics", results)


if __name__ == "__main__":
    main()
