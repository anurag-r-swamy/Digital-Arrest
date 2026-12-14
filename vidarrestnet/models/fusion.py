"""Multimodal Fusion Classifier implementation in PyTorch."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vidarrestnet.config import FusionConfig, RiskLevel

logger = logging.getLogger("vidarrestnet.models.fusion")


class MultimodalFusionNet(nn.Module):
    """Deep learning fusion classifier combining visual, acoustic, semantic, and metadata embeddings.

    Input embedding dimensions:
      - Visual branch: 256
      - Acoustic branch: 128
      - Semantic branch: 64
      - Metadata branch: 32
      Total concatenated input dimension: 480

    Classifier:
      Linear(480, 256) -> ReLU -> Dropout(0.4) ->
      Linear(256, 128) -> ReLU -> Dropout(0.3) ->
      Linear(128, 4) -> (LOW, MODERATE, HIGH, CRITICAL)
    """

    def __init__(self, config: Optional[FusionConfig] = None):
        super().__init__()
        self.config = config or FusionConfig()

        self.classifier = nn.Sequential(
            nn.Linear(self.config.total_dim, self.config.hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(self.config.dropout_1),
            nn.Linear(self.config.hidden_dim_1, self.config.hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(self.config.dropout_2),
            nn.Linear(self.config.hidden_dim_2, self.config.num_classes),
        )

    def forward(
        self,
        visual_emb: torch.Tensor,
        acoustic_emb: torch.Tensor,
        semantic_emb: torch.Tensor,
        metadata_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass concatenating the four modality embeddings.

        Shape expectations:
          visual_emb: (batch_size, 256)
          acoustic_emb: (batch_size, 128)
          semantic_emb: (batch_size, 64)
          metadata_emb: (batch_size, 32)
        Returns:
          logits: (batch_size, 4)
        """
        combined = torch.cat([visual_emb, acoustic_emb, semantic_emb, metadata_emb], dim=-1)
        logits = self.classifier(combined)
        return logits


@dataclass
class FusionInferenceOutput:
    is_trained: bool
    risk_level: RiskLevel
    calibrated_probability: Optional[float]
    class_probabilities: Optional[Dict[str, float]]
    logits: Optional[List[float]]
    notes: str


class FusionModelManager:
    """Manages the PyTorch Multimodal Fusion model lifecycle, missing modalities, and inference."""

    CLASS_MAPPING = {
        0: RiskLevel.LOW,
        1: RiskLevel.MODERATE,
        2: RiskLevel.HIGH,
        3: RiskLevel.CRITICAL,
    }

    def __init__(self, config: Optional[FusionConfig] = None, weights_path: Optional[str] = None):
        self.config = config or FusionConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MultimodalFusionNet(self.config).to(self.device)
        self.is_weights_loaded = False
        self.weights_path = weights_path

        if weights_path:
            self.load_weights(weights_path)

    def load_weights(self, path: str) -> bool:
        """Loads trained model weights from a checkpoint file."""
        try:
            state = torch.load(path, map_location=self.device)
            if "model_state_dict" in state:
                self.model.load_state_dict(state["model_state_dict"])
            else:
                self.model.load_state_dict(state)
            self.model.eval()
            self.is_weights_loaded = True
            logger.info(f"Loaded trained multimodal weights from {path}")
            return True
        except Exception as e:
            logger.warning(f"Failed to load weights from {path}: {e}. Retaining untrained state.")
            self.is_weights_loaded = False
            return False

    def predict(
        self,
        visual_emb: Optional[np.ndarray],
        acoustic_emb: Optional[np.ndarray],
        semantic_emb: Optional[np.ndarray],
        metadata_emb: Optional[np.ndarray],
    ) -> FusionInferenceOutput:
        """Performs inference. If weights are absent, explicitly reports untrained research state."""
        if not self.is_weights_loaded:
            return FusionInferenceOutput(
                is_trained=False,
                risk_level=RiskLevel.INCONCLUSIVE,
                calibrated_probability=None,
                class_probabilities=None,
                logits=None,
                notes=(
                    "No trained multimodal weights installed. The application is running the verified "
                    "explainable baseline rule detector. Multimodal weights must be trained separately."
                ),
            )

        # Handle missing modalities explicitly
        # In research model, missing modalities can be represented by masked zero embeddings with presence flags in metadata
        v = torch.tensor(
            visual_emb if visual_emb is not None else np.zeros(self.config.video_dim, dtype=np.float32),
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)

        a = torch.tensor(
            acoustic_emb if acoustic_emb is not None else np.zeros(self.config.audio_dim, dtype=np.float32),
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)

        s = torch.tensor(
            semantic_emb if semantic_emb is not None else np.zeros(self.config.semantic_dim, dtype=np.float32),
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)

        m = torch.tensor(
            metadata_emb if metadata_emb is not None else np.zeros(self.config.metadata_dim, dtype=np.float32),
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(v, a, s, m)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            pred_class = int(np.argmax(probs))

        pred_risk = self.CLASS_MAPPING.get(pred_class, RiskLevel.INCONCLUSIVE)
        prob_dict = {
            RiskLevel.LOW.value: float(probs[0]),
            RiskLevel.MODERATE.value: float(probs[1]),
            RiskLevel.HIGH.value: float(probs[2]),
            RiskLevel.CRITICAL.value: float(probs[3]),
        }

        return FusionInferenceOutput(
            is_trained=True,
            risk_level=pred_risk,
            calibrated_probability=float(probs[pred_class]),
            class_probabilities=prob_dict,
            logits=[float(x) for x in logits.squeeze(0).cpu().numpy()],
            notes="Prediction generated by trained MultimodalFusionNet.",
        )
