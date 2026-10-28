"""Evaluate performance slices by available skin-tone, gender, and accent metadata."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from scripts.reporting import binary_metrics, format_value, write_csv, write_markdown


def bias_rows(rows: list[dict[str, str]], score_column: str, metadata_columns: tuple[str, ...]) -> list[dict[str, Any]]:
    """Calculate metrics for each observed metadata group."""
    if not rows or "y_true" not in rows[0] or score_column not in rows[0]:
        raise ValueError(f"CSV requires y_true and {score_column} columns.")
    output: list[dict[str, Any]] = []
    for metadata in metadata_columns:
        groups = sorted({row.get(metadata, "").strip() for row in rows if row.get(metadata, "").strip()})
        for group in groups:
            subset = [row for row in rows if row.get(metadata, "").strip() == group]
            metrics = binary_metrics([row["y_true"] for row in subset], [row[score_column] for row in subset])
            output.append(
                {
                    "metadata": metadata,
                    "group": group,
                    "score_column": score_column,
                    **{key: format_value(value) for key, value in metrics.items()},
                }
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run metadata-aware bias checks.")
    parser.add_argument("--input", default="reports/evaluation_input.csv")
    parser.add_argument("--score-column", default="fused")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    with Path(args.input).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    results = bias_rows(rows, args.score_column, ("skin_tone", "gender", "accent"))
    write_csv(Path(args.output_dir) / "bias_metrics.csv", results)
    write_markdown(Path(args.output_dir) / "bias_metrics.md", "Bias and subgroup performance", results)


if __name__ == "__main__":
    main()
