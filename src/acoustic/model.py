"""Acoustic CNN and inference wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from src.acoustic.features import extract_features
from src.utils.interfaces import BranchOutput


class AcousticCNN(nn.Module if nn is not None else object):
    """2D CNN with shared embedding and two binary heads."""

    def __init__(self, in_channels: int = 5, embedding_dim: int = 128) -> None:
        if nn is None:
            raise RuntimeError("PyTorch is required for AcousticCNN.")
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(in_channels, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embedding = nn.Linear(128, embedding_dim)
        self.stress_head = nn.Linear(embedding_dim, 1)
        self.spoof_head = nn.Linear(embedding_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return logits for stress and spoof plus shared embedding."""
        feats = self.features(x)
        pooled = self.pool(feats).flatten(1)
        emb = self.embedding(pooled)
        stress = self.stress_head(emb).squeeze(1)
        spoof = self.spoof_head(emb).squeeze(1)
        return stress, spoof, emb


@dataclass(frozen=True)
class AcousticPrediction:
    """Structured acoustic prediction output."""

    stress_probability: float
    spoof_probability: float
    embedding: np.ndarray


class AcousticBranch:
    """Acoustic branch with local-checkpoint inference."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for AcousticBranch.")
        self.config = config or {}
        self.embedding_dim = int(self.config.get("embedding_dim", 128))
        self.sample_rate = int(self.config.get("sample_rate", 16000))
        self.n_mels = int(self.config.get("n_mels", 64))
        self.n_mfcc = int(self.config.get("n_mfcc", 13))
        self.device = _resolve_device(str(self.config.get("device", "auto")))
        self.model = AcousticCNN(in_channels=5, embedding_dim=self.embedding_dim).to(self.device).eval()
        model_path = str(self.config.get("model_path", "")).strip()
        self._ready = False
        if model_path:
            checkpoint_path = Path(model_path)
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                state_dict = checkpoint.get("state_dict", checkpoint)
                self.model.load_state_dict(state_dict)
                self._ready = True

    def infer(self, chunk: Any) -> BranchOutput:
        """Infer stress/pressure and synthetic-voice evidence."""
        audio = _extract_audio(chunk)
        if audio is None or audio.size == 0:
            return BranchOutput(0.0, np.zeros(self.embedding_dim, dtype=np.float32), {}, "No audio found in chunk.")
        if not self._ready:
            return BranchOutput(
                0.0,
                np.zeros(self.embedding_dim, dtype=np.float32),
                {},
                "Acoustic checkpoint unavailable (set acoustic.model_path).",
            )
        features = extract_features(
            audio=audio,
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
            n_mfcc=self.n_mfcc,
        )
        tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
        with torch.no_grad():
            stress_logit, spoof_logit, embedding = self.model(tensor)
            stress_prob = float(torch.sigmoid(stress_logit).item())
            spoof_prob = float(torch.sigmoid(spoof_logit).item())
            emb = embedding.squeeze(0).cpu().numpy().astype(np.float32)
        score = float((stress_prob + spoof_prob) / 2.0)
        labels = {"stress_pressure": stress_prob, "synthetic_voice": spoof_prob}
        explanation = (
            f"Stress={stress_prob:.2f}, synthetic-voice={spoof_prob:.2f} from acoustic cues."
        )
        return BranchOutput(score=score, embedding=emb, labels=labels, explanation=explanation)


def _conv_block(in_channels: int, out_channels: int) -> Any:
    if nn is None:
        raise RuntimeError("PyTorch is required for convolution blocks.")
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


def _resolve_device(device: str) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for device resolution.")
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _extract_audio(chunk: Any) -> np.ndarray | None:
    if isinstance(chunk, np.ndarray):
        return chunk.astype(np.float32).reshape(-1)
    if isinstance(chunk, dict):
        if "audio" in chunk:
            return np.asarray(chunk["audio"], dtype=np.float32).reshape(-1)
    if hasattr(chunk, "audio"):
        return np.asarray(getattr(chunk, "audio"), dtype=np.float32).reshape(-1)
    return None
