"""CSV-backed dataset for semantic multi-label training."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - handled by runtime guards
    torch = None  # type: ignore[assignment]

    class Dataset:  # type: ignore[no-redef]
        """Fallback Dataset base when torch is unavailable."""

        pass

LABEL_COLUMNS = [
    "arrest_threat",
    "secrecy_demand",
    "money_request",
    "authority_impersonation",
    "urgency_isolation",
]


@dataclass(frozen=True)
class SemanticSample:
    """One transcript training sample and its labels."""

    text: str
    lang: str
    labels: Any


class SemanticDataset(Dataset):
    """Load a semantic CSV with required text, lang, and five binary labels."""

    def __init__(
        self,
        csv_path: str | Path,
        tokenizer: Any,
        max_length: int = 128,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for SemanticDataset.")
        self.csv_path = Path(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self._load_samples()

    def _load_samples(self) -> list[SemanticSample]:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Semantic dataset not found: {self.csv_path}")
        with self.csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"text", "lang", *LABEL_COLUMNS}
            if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                raise ValueError(
                    f"CSV must contain columns: text, lang, {', '.join(LABEL_COLUMNS)}"
                )
            rows: list[SemanticSample] = []
            for index, row in enumerate(reader):
                text = (row.get("text") or "").strip()
                lang = (row.get("lang") or "unknown").strip()
                if not text:
                    continue
                labels = []
                for label in LABEL_COLUMNS:
                    value = row.get(label, "0")
                    if str(value).strip() not in {"0", "1"}:
                        raise ValueError(f"Row {index} has invalid {label}: {value}")
                    labels.append(float(int(str(value).strip())))
                rows.append(
                    SemanticSample(
                        text=text,
                        lang=lang,
                        labels=torch.tensor(labels, dtype=torch.float32),
                    )
                )
        if not rows:
            raise ValueError(f"No usable rows found in {self.csv_path}")
        return rows

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        encoded = self.tokenizer(
            sample.text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": sample.labels,
        }

    def label_matrix(self) -> Any:
        """Return stacked labels for weighting and analysis."""
        return torch.stack([sample.labels for sample in self.samples], dim=0)
