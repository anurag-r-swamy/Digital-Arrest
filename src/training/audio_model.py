"""Trainable PyTorch Audio Analysis Model for acoustic scam indicator detection."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn

from src.config import AudioModelConfig


class AudioScamClassifier(nn.Module):
    """Deep 2D CNN acoustic model classifying Log-Mel Spectrogram representations."""

    def __init__(self, config: AudioModelConfig):
        super().__init__()
        self.config = config

        self.conv_layers = nn.Sequential(
            # Block 1: (1, 64, T) -> (32, 32, T/2)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Block 2: (32, 32, T/2) -> (64, 16, T/4)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # Block 3: (64, 16, T/4) -> (128, 8, T/8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.proj = nn.Sequential(
            nn.Linear(128 * 4 * 4, self.config.embedding_dim),
            nn.BatchNorm1d(self.config.embedding_dim),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.config.embedding_dim, self.config.num_classes),
        )

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts fixed 128-D acoustic embedding.

        x: (batch_size, 1, n_mels, time_frames)
        Returns: (batch_size, 128)
        """
        feats = self.conv_layers(x)
        flat = feats.flatten(1)
        emb = self.proj(flat)
        return emb

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        x: (batch_size, 1, n_mels, time_frames)
        Returns: (logits (B, num_classes), embedding (B, 128))
        """
        emb = self.extract_embedding(x)
        logits = self.classifier(emb)
        return logits, emb
