"""Evaluate single-branch versus fused fusion configurations."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.fusion.train import simulate_call_outputs


def main() -> None:
    """Write an ablation metrics table for each branch and all branches."""
    branches = ("acoustic", "semantic", "visual")
    embeddings, scores, masks, targets = simulate_call_outputs(1000, branches, seed=42)
    rows = []
    for name, indices in [("acoustic", [0]), ("semantic", [1]), ("visual", [2]), ("fused", [0, 1, 2])]:
        selected_scores = scores[:, indices] * masks[:, indices]
        denominator = np.maximum(masks[:, indices].sum(axis=1), 1.0)
        predictions = (selected_scores.sum(axis=1) / denominator >= 0.55).astype(np.float32)
        rows.append(
            {
                "configuration": name,
                "accuracy": accuracy_score(targets, predictions),
                "precision": precision_score(targets, predictions, zero_division=0),
                "recall": recall_score(targets, predictions, zero_division=0),
                "f1": f1_score(targets, predictions, zero_division=0),
            }
        )
    output = Path("reports/fusion_ablation.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    markdown = Path("reports/fusion_ablation.md")
    with markdown.open("w", encoding="utf-8") as handle:
        handle.write("| Configuration | Accuracy | Precision | Recall | F1 |\n|---|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['configuration']} | {row['accuracy']:.3f} | {row['precision']:.3f} | "
                f"{row['recall']:.3f} | {row['f1']:.3f} |\n"
            )


if __name__ == "__main__":
    main()
