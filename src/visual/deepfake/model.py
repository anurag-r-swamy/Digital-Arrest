"""Temporal face-sequence deepfake model and audio-visual synchrony helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - runtime guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


class TemporalDeepfakeModel(nn.Module if nn is not None else object):
    """EfficientNet-B0 frame encoder followed by a two-layer Transformer."""

    def __init__(
        self,
        embedding_dim: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        pretrained: bool = False,
    ) -> None:
        if torch is None or nn is None:
            raise RuntimeError("PyTorch is required for TemporalDeepfakeModel.")
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError("timm is required for TemporalDeepfakeModel.") from exc

        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        backbone_dim = int(self.backbone.num_features)
        self.frame_projection = nn.Linear(backbone_dim, embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=transformer_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers,
        )
        self.classifier = nn.Linear(embedding_dim, 1)
        self.embedding_dim = embedding_dim

    def forward(
        self,
        frames: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fake logits and pooled temporal embeddings."""
        if frames.ndim != 5:
            raise ValueError("frames must have shape [batch, time, channels, height, width].")
        batch, time, channels, height, width = frames.shape
        flattened = frames.reshape(batch * time, channels, height, width)
        frame_features = self.backbone(flattened)
        frame_embeddings = self.frame_projection(frame_features).reshape(batch, time, self.embedding_dim)
        encoded = self.temporal_encoder(frame_embeddings, src_key_padding_mask=frame_mask)
        if frame_mask is None:
            pooled = encoded.mean(dim=1)
        else:
            valid = (~frame_mask).unsqueeze(-1).float()
            pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled).squeeze(1), pooled


@dataclass(frozen=True)
class LipSyncResult:
    """Audio-visual synchrony result."""

    score: float
    mouth_motion: np.ndarray
    audio_energy: np.ndarray
    correlation: float


def compute_lip_sync_score(
    landmarks: Sequence[np.ndarray] | np.ndarray,
    audio: np.ndarray,
    sample_rate: int = 16000,
    frame_rate: float = 5.0,
) -> LipSyncResult:
    """Correlate mouth-region motion with frame-aligned audio energy.

    Landmarks are expected in the five-point MTCNN order:
    left eye, right eye, nose, left mouth, right mouth. If richer landmarks
    are available, the final two points are still used as mouth anchors.
    """
    landmark_array = np.asarray(landmarks, dtype=np.float32)
    if landmark_array.ndim == 2 and landmark_array.shape[1] >= 2:
        landmark_array = landmark_array[None, ...]
    if landmark_array.ndim != 3 or landmark_array.shape[0] < 2:
        return LipSyncResult(0.0, np.zeros(0), np.zeros(0), 0.0)

    mouth_points = landmark_array[:, -2:, :2]
    mouth_centers = mouth_points.mean(axis=1)
    mouth_motion = np.linalg.norm(np.diff(mouth_centers, axis=0), axis=1)
    mouth_motion = _standardize(mouth_motion)

    audio_values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio_values.size == 0:
        return LipSyncResult(0.0, mouth_motion, np.zeros(0), 0.0)
    frame_count = mouth_motion.size
    audio_energy = _frame_energy(audio_values, sample_rate, frame_count, frame_rate)
    audio_energy = _standardize(audio_energy)
    if frame_count < 2 or np.std(mouth_motion) < 1e-6 or np.std(audio_energy) < 1e-6:
        return LipSyncResult(0.0, mouth_motion, audio_energy, 0.0)

    correlation = float(np.corrcoef(mouth_motion, audio_energy)[0, 1])
    if not np.isfinite(correlation):
        correlation = 0.0
    score = float(np.clip((correlation + 1.0) / 2.0, 0.0, 1.0))
    return LipSyncResult(score, mouth_motion, audio_energy, correlation)


def _frame_energy(audio: np.ndarray, sample_rate: int, frame_count: int, frame_rate: float) -> np.ndarray:
    duration = max(audio.size / float(sample_rate), frame_count / max(frame_rate, 1e-6))
    edges = np.linspace(0.0, duration, frame_count + 1)
    values = np.zeros(frame_count, dtype=np.float32)
    for index in range(frame_count):
        start = int(round(edges[index] * sample_rate))
        end = min(audio.size, int(round(edges[index + 1] * sample_rate)))
        if end > start:
            values[index] = float(np.sqrt(np.mean(audio[start:end] ** 2)))
    return values


def _standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return (values - values.mean()) / max(float(values.std()), 1e-6)
