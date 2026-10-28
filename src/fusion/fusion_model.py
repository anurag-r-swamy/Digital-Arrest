"""Late-fusion and cross-modal attention models with missing-branch masks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - runtime guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from src.utils.interfaces import BranchOutput

DEFAULT_BRANCHES = ("acoustic", "semantic", "visual")


class LateFusionMLP(nn.Module if nn is not None else object):
    """Baseline MLP over fixed branch embeddings, scores, and availability mask."""

    def __init__(self, branch_names: Sequence[str] = DEFAULT_BRANCHES, embedding_dim: int = 128, hidden_dim: int = 128) -> None:
        if torch is None or nn is None:
            raise RuntimeError("PyTorch is required for fusion models.")
        super().__init__()
        self.branch_names = tuple(branch_names)
        input_dim = len(self.branch_names) * (embedding_dim + 2)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, embeddings: torch.Tensor, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return normalized risk logits."""
        features = torch.cat([embeddings, scores.unsqueeze(-1), mask.unsqueeze(-1)], dim=-1)
        return self.network(features.flatten(start_dim=1)).squeeze(-1)


class CrossModalAttentionFusion(nn.Module if nn is not None else object):
    """Cross-modal self-attention over branch tokens with key padding masks."""

    def __init__(
        self,
        branch_names: Sequence[str] = DEFAULT_BRANCHES,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        heads: int = 4,
        layers: int = 2,
    ) -> None:
        if torch is None or nn is None:
            raise RuntimeError("PyTorch is required for fusion models.")
        super().__init__()
        self.branch_names = tuple(branch_names)
        self.embedding_projection = nn.Linear(embedding_dim, hidden_dim)
        self.score_projection = nn.Linear(1, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True,
            activation="gelu",
        )
        self.attention = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.output = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, embeddings: torch.Tensor, scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return normalized risk logits while ignoring missing branch tokens."""
        tokens = self.embedding_projection(embeddings) + self.score_projection(scores.unsqueeze(-1))
        encoded = self.attention(tokens, src_key_padding_mask=~mask.bool())
        valid = mask.unsqueeze(-1).float()
        pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.output(pooled).squeeze(-1)


class FusionModel:
    """Runtime adapter for late or attention fusion."""

    def __init__(
        self,
        mode: str = "late",
        branch_names: Sequence[str] = DEFAULT_BRANCHES,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        device: str = "auto",
    ) -> None:
        if mode not in {"late", "attention"}:
            raise ValueError(f"Unsupported fusion mode: {mode}")
        if torch is None:
            raise RuntimeError("PyTorch is required for FusionModel.")
        self.mode = mode
        self.branch_names = tuple(branch_names)
        self.embedding_dim = embedding_dim
        self.device = _resolve_device(device)
        model_cls = LateFusionMLP if mode == "late" else CrossModalAttentionFusion
        self.model = model_cls(self.branch_names, embedding_dim, hidden_dim).to(self.device).eval()
        self._ready = False

    def load(self, checkpoint_path: str) -> None:
        """Load a local trained fusion checkpoint."""
        state = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(state.get("state_dict", state))
        self.model.to(self.device).eval()
        self._ready = True

    def combine(self, outputs: Mapping[str, BranchOutput]) -> BranchOutput:
        """Fuse outputs, retaining fixed slots and masks for ablation."""
        embeddings, scores, mask = _pack_outputs(outputs, self.branch_names, self.embedding_dim)
        if not self._ready:
            available_scores = [output.score for output in outputs.values()]
            score = float(np.clip(np.mean(available_scores), 0.0, 1.0)) if available_scores else 0.0
            embedding = np.concatenate([output.embedding for output in outputs.values()]) if outputs else np.zeros(0, dtype=np.float32)
        else:
            with torch.no_grad():
                logits = self.model(
                    torch.from_numpy(embeddings).unsqueeze(0).to(self.device),
                    torch.from_numpy(scores).unsqueeze(0).to(self.device),
                    torch.from_numpy(mask).unsqueeze(0).to(self.device),
                )
                score = float(torch.sigmoid(logits).item())
            embedding = embeddings[mask.astype(bool)].reshape(-1)
        labels = {name: dict(output.labels) for name, output in outputs.items()}
        explanation = "; ".join(output.explanation for output in outputs.values() if output.explanation)
        return BranchOutput(score=score, embedding=embedding, labels=labels, explanation=explanation)


def _pack_outputs(outputs: Mapping[str, BranchOutput], branch_names: Sequence[str], embedding_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    embeddings = np.zeros((len(branch_names), embedding_dim), dtype=np.float32)
    scores = np.zeros(len(branch_names), dtype=np.float32)
    mask = np.zeros(len(branch_names), dtype=np.float32)
    for index, name in enumerate(branch_names):
        output = outputs.get(name)
        if output is None:
            continue
        vector = np.asarray(output.embedding, dtype=np.float32).reshape(-1)
        embeddings[index, : min(embedding_dim, vector.size)] = vector[:embedding_dim]
        scores[index] = float(np.clip(output.score, 0.0, 1.0))
        mask[index] = 1.0
    return embeddings, scores, mask


def _resolve_device(name: str) -> Any:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
