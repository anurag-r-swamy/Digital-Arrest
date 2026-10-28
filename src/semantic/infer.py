"""Sliding-window semantic inference over rolling transcripts."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
except ImportError:  # pragma: no cover - runtime guard
    torch = None  # type: ignore[assignment]

from src.semantic.dataset import LABEL_COLUMNS
from src.semantic.model import SemanticClassifier, build_artifacts
from src.utils.interfaces import BranchOutput


@dataclass(frozen=True)
class TranscriptToken:
    """One rolling transcript unit with timestamp."""

    text: str
    timestamp: float
    lang: str = "unknown"


class SemanticBranch:
    """Semantic branch using local checkpoint and sliding transcript windows."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for semantic inference.")
        self.config = config or {}
        self.window_seconds = float(self.config.get("window_seconds", 12.0))
        self.stride_seconds = float(self.config.get("stride_seconds", 4.0))
        self.threshold = float(self.config.get("label_threshold", 0.5))
        self.device = _resolve_device(str(self.config.get("device", "auto")))
        self._history: deque[TranscriptToken] = deque()
        self._last_window_start = -1e9
        self._model: SemanticClassifier | None = None
        self._tokenizer: Any | None = None

        model_path = str(self.config.get("local_model_path", "")).strip()
        if not model_path:
            self._available = False
            self._embedding_dim = int(self.config.get("embedding_dim", 128))
            return
        artifacts = build_artifacts(self.config, for_inference=True)
        checkpoint = torch.load(Path(model_path) / "best.pt", map_location="cpu")
        artifacts.model.load_state_dict(checkpoint["state_dict"])
        self._model = artifacts.model.to(self.device).eval()
        self._tokenizer = artifacts.tokenizer
        self._embedding_dim = int(self._model.classifier.in_features)
        self._available = True

    def infer(self, chunk: Any) -> BranchOutput:
        """Run semantic window inference from transcript chunks."""
        token = _chunk_to_token(chunk)
        if token is None:
            return BranchOutput(
                0.0,
                np.zeros(self._embedding_dim, dtype=np.float32),
                {},
                "No transcript text available for semantic analysis.",
            )
        self._history.append(token)
        cutoff = token.timestamp - self.window_seconds
        while self._history and self._history[0].timestamp < cutoff:
            self._history.popleft()

        if token.timestamp - self._last_window_start < self.stride_seconds:
            return BranchOutput(
                0.0,
                np.zeros(self._embedding_dim, dtype=np.float32),
                {},
                "Waiting for next semantic stride window.",
            )
        self._last_window_start = token.timestamp

        if not self._available or self._model is None or self._tokenizer is None:
            return BranchOutput(
                0.0,
                np.zeros(self._embedding_dim, dtype=np.float32),
                {},
                "Semantic checkpoint not available (set semantic.local_model_path).",
            )

        text = " ".join(item.text for item in self._history).strip()
        if not text:
            return BranchOutput(0.0, np.zeros(self._embedding_dim, dtype=np.float32), {}, "Transcript window is empty.")

        encoded = self._tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=int(self.config.get("window_tokens", 128)),
            return_tensors="pt",
        )
        with torch.no_grad():
            logits, pooled = self._model(
                input_ids=encoded["input_ids"].to(self.device),
                attention_mask=encoded["attention_mask"].to(self.device),
            )
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
            embedding = pooled.squeeze(0).cpu().numpy().astype(np.float32)

        labels = {name: float(probs[idx]) for idx, name in enumerate(LABEL_COLUMNS)}
        active = [name for name, value in labels.items() if value >= self.threshold]
        score = float(np.mean(probs))
        explanation = (
            f"Semantic cues above threshold ({self.threshold:.2f}): {', '.join(active)}."
            if active
            else "No strong scam-language cue in current transcript window."
        )
        return BranchOutput(score=score, embedding=embedding, labels=labels, explanation=explanation)


def infer(chunk: Any, config: dict[str, Any] | None = None) -> BranchOutput:
    """Single-call helper for one-shot semantic inference."""
    return SemanticBranch(config).infer(chunk)


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _chunk_to_token(chunk: Any) -> TranscriptToken | None:
    if isinstance(chunk, str):
        text = chunk.strip()
        return TranscriptToken(text=text, timestamp=0.0) if text else None
    if not isinstance(chunk, dict):
        return None
    text = str(chunk.get("text") or chunk.get("transcript") or "").strip()
    if not text:
        return None
    timestamp = float(chunk.get("timestamp", chunk.get("time", 0.0)) or 0.0)
    lang = str(chunk.get("lang", "unknown"))
    return TranscriptToken(text=text, timestamp=timestamp, lang=lang)
