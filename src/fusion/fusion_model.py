"""Trainable Multimodal Fusion Model with missing-modality mask handling."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import FusionModelConfig, RiskCategory
from src.data.validators import INT_TO_LABEL


class MultimodalFusionClassifier(nn.Module):
    """Combines learned embeddings from Video (128), Audio (128), and Transcript (128) models.

    Integrates a modality presence mask to handle missing modalities without fabricated inputs.
    """

    def __init__(self, config: FusionModelConfig):
        super().__init__()
        self.config = config

        total_input_dim = self.config.video_dim + self.config.audio_dim + self.config.transcript_dim + 3  # +3 for presence mask

        # Gated fusion architecture
        self.fusion_net = nn.Sequential(
            nn.Linear(total_input_dim, self.config.fusion_hidden * 2),
            nn.BatchNorm1d(self.config.fusion_hidden * 2),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.fusion_hidden * 2, self.config.fusion_hidden),
            nn.BatchNorm1d(self.config.fusion_hidden),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.fusion_hidden, self.config.num_classes),
        )

    def forward(
        self,
        v_emb: torch.Tensor,
        a_emb: torch.Tensor,
        t_emb: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with explicit missing-modality masking.

        v_emb: (batch_size, 128)
        a_emb: (batch_size, 128)
        t_emb: (batch_size, 128)
        modality_mask: (batch_size, 3) where columns correspond to [has_v, has_a, has_t]
        Returns: logits (batch_size, 4)
        """
        # Zero out missing modalities explicitly so absent signals contribute zero activation
        v_masked = v_emb * modality_mask[:, 0:1]
        a_masked = a_emb * modality_mask[:, 1:2]
        t_masked = t_emb * modality_mask[:, 2:3]

        # Concatenate embeddings and presence mask
        combined = torch.cat([v_masked, a_masked, t_masked, modality_mask], dim=1)
        logits = self.fusion_net(combined)
        return logits

    def predict_single(
        self,
        v_emb: Optional[torch.Tensor],
        a_emb: Optional[torch.Tensor],
        t_emb: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[RiskCategory, float, float, Dict[str, float]]:
        """Inference for a single test sample.

        Returns (risk_category, scam_risk_probability, confidence_percentage, class_probabilities).
        """
        self.eval()
        with torch.no_grad():
            has_v = v_emb is not None
            has_a = a_emb is not None
            has_t = t_emb is not None

            if not has_v and not has_a and not has_t:
                return RiskCategory.INCONCLUSIVE, 0.0, 0.0, {}

            v = v_emb if has_v else torch.zeros((1, self.config.video_dim), device=device)
            a = a_emb if has_a else torch.zeros((1, self.config.audio_dim), device=device)
            t = t_emb if has_t else torch.zeros((1, self.config.transcript_dim), device=device)

            mask = torch.tensor(
                [[1.0 if has_v else 0.0, 1.0 if has_a else 0.0, 1.0 if has_t else 0.0]],
                dtype=torch.float32,
                device=device,
            )

            logits = self.forward(v, a, t, mask)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

            # Calibrated decision thresholds to minimize false positives
            scam_prob = float(probs[2] + probs[3])
            if probs[3] >= 0.55 or (scam_prob >= 0.72 and probs[3] >= probs[2]):
                pred_risk = RiskCategory.CRITICAL
                confidence = float(probs[3] * 100.0)
            elif scam_prob >= 0.58:
                pred_risk = RiskCategory.HIGH
                confidence = float(scam_prob * 100.0)
            elif (probs[1] + scam_prob) >= 0.48:
                pred_risk = RiskCategory.MODERATE
                confidence = float(max(probs[1], scam_prob) * 100.0)
            else:
                pred_risk = RiskCategory.LOW
                confidence = float(probs[0] * 100.0)

            class_probs = {
                "Low": float(probs[0]),
                "Moderate": float(probs[1]),
                "High": float(probs[2]),
                "Critical": float(probs[3]),
            }

            return pred_risk, scam_prob, confidence, class_probs
