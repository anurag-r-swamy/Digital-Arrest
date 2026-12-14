"""Trainable PyTorch Transformer Text Classifier for conversational scam detection."""

from __future__ import annotations

import math
from typing import Tuple
import torch
import torch.nn as nn

from src.config import TranscriptModelConfig


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, d_model)
        return x + self.pe[:, :x.size(1)]


class TranscriptScamClassifier(nn.Module):
    """Transformer-based text classifier identifying digital arrest conversational indicators."""

    def __init__(self, config: TranscriptModelConfig):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(self.config.vocab_size, self.config.d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(self.config.d_model, max_len=self.config.max_length)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.n_heads,
            dim_feedforward=self.config.dim_feedforward,
            dropout=self.config.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.config.num_layers)

        self.proj = nn.Sequential(
            nn.Linear(self.config.d_model, self.config.embedding_dim),
            nn.LayerNorm(self.config.embedding_dim),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.config.embedding_dim, self.config.num_classes),
        )

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts fixed 128-D semantic representation.

        x: (batch_size, seq_len) token IDs
        Returns: (batch_size, 128)
        """
        # Create padding mask (True where token == 0)
        padding_mask = (x == 0)

        emb = self.embedding(x) * math.sqrt(self.config.d_model)
        emb = self.pos_encoder(emb)
        encoded = self.transformer(emb, src_key_padding_mask=padding_mask)

        # Masked average pooling
        mask_expanded = (~padding_mask).unsqueeze(-1).float()
        sum_pooled = torch.sum(encoded * mask_expanded, dim=1)
        lengths = torch.clamp(mask_expanded.sum(dim=1), min=1.0)
        pooled = sum_pooled / lengths

        transcript_emb = self.proj(pooled)
        return transcript_emb

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        x: (batch_size, seq_len)
        Returns: (logits (B, num_classes), embedding (B, 128))
        """
        emb = self.extract_embedding(x)
        logits = self.classifier(emb)
        return logits, emb
