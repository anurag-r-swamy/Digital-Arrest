"""Multilingual transformer multi-label semantic classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - runtime guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from src.semantic.dataset import LABEL_COLUMNS


@dataclass(frozen=True)
class SemanticModelArtifacts:
    """Loaded model bundle for training/inference."""

    model: "SemanticClassifier"
    tokenizer: Any
    label_names: list[str]


class SemanticClassifier(nn.Module if nn is not None else object):
    """Transformer encoder with dropout and multi-label linear head."""

    def __init__(
        self,
        base_model_name: str = "xlm-roberta-base",
        num_labels: int = 5,
        dropout: float = 0.2,
        local_files_only: bool = False,
    ) -> None:
        if nn is None:
            raise RuntimeError("PyTorch is required for SemanticClassifier.")
        super().__init__()
        try:
            from transformers import AutoConfig, AutoModel
        except ImportError as exc:
            raise RuntimeError("transformers is required for SemanticClassifier.") from exc
        self.base_model_name = base_model_name
        config = AutoConfig.from_pretrained(
            base_model_name,
            num_labels=num_labels,
            local_files_only=local_files_only,
        )
        self.encoder = AutoModel.from_pretrained(
            base_model_name,
            config=config,
            local_files_only=local_files_only,
        )
        hidden = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return logits and pooled embedding."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits, pooled


def build_artifacts(config: dict[str, Any], for_inference: bool = False) -> SemanticModelArtifacts:
    """Create model/tokenizer from config with local inference safety."""
    model_name = str(config.get("model_name", "xlm-roberta-base"))
    local_path = str(config.get("local_model_path", "")).strip()
    dropout = float(config.get("dropout", 0.2))
    source = local_path or model_name
    local_only = bool(for_inference and local_path)
    model = SemanticClassifier(
        base_model_name=source,
        num_labels=len(LABEL_COLUMNS),
        dropout=dropout,
        local_files_only=local_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    if for_inference and local_path and not Path(local_path).exists():
        raise FileNotFoundError(f"local_model_path does not exist: {local_path}")
    return SemanticModelArtifacts(model=model, tokenizer=tokenizer, label_names=list(LABEL_COLUMNS))
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for semantic model artifacts.") from exc
