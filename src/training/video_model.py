"""Trainable PyTorch Video Analysis Model for digital arrest scam detection."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torchvision.models as models

from src.config import VideoModelConfig


class VideoScamClassifier(nn.Module):
    """Computer-vision model analyzing sampled video frames with temporal aggregation."""

    def __init__(self, config: VideoModelConfig):
        super().__init__()
        self.config = config

        # MobileNetV3-Small backbone for efficient, robust visual feature extraction
        # weights=None ensures fully offline instantiation without downloading over internet
        mobilenet = models.mobilenet_v3_small(weights=None)
        # Extract visual feature layers up to the classifier
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Project 576 backbone channels to embedding_dim (128)
        self.proj = nn.Sequential(
            nn.Linear(576, self.config.embedding_dim),
            nn.BatchNorm1d(self.config.embedding_dim),
            nn.ReLU(),
        )

        # Temporal aggregation over num_frames (Bi-directional GRU)
        self.temporal_gru = nn.GRU(
            input_size=self.config.embedding_dim,
            hidden_size=self.config.embedding_dim // 2,
            batch_first=True,
            bidirectional=True,
        )

        # Final classification head: 4 classes (Low, Moderate, High, Critical)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.config.embedding_dim, self.config.num_classes),
        )

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts fixed 128-D temporal visual representation.

        x: (batch_size, num_frames, 3, 224, 224)
        Returns: (batch_size, 128)
        """
        B, T, C, H, W = x.shape
        # Collapse batch and time to pass through 2D CNN backbone
        x_flat = x.view(B * T, C, H, W)
        feats = self.backbone(x_flat)  # (B*T, 576, 7, 7)
        pooled = self.pool(feats).flatten(1)  # (B*T, 576)
        proj = self.proj(pooled)  # (B*T, 128)

        # Reshape back to temporal sequence
        seq = proj.view(B, T, self.config.embedding_dim)  # (B, T, 128)
        gru_out, _ = self.temporal_gru(seq)  # (B, T, 128)

        # Mean temporal pooling across frames
        video_emb = torch.mean(gru_out, dim=1)  # (B, 128)
        return video_emb

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        x: (batch_size, num_frames, 3, 224, 224)
        Returns: (logits (B, num_classes), embedding (B, 128))
        """
        emb = self.extract_embedding(x)
        logits = self.classifier(emb)
        return logits, emb
