"""FER2013 classifier and temporal emotion aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - runtime guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

FER2013_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


class FERClassifier(nn.Module if nn is not None else object):
    """Small ResNet18-based seven-class facial emotion classifier."""

    def __init__(self, pretrained: bool = False, embedding_dim: int = 128) -> None:
        if torch is None or nn is None:
            raise RuntimeError("PyTorch and torchvision are required for FERClassifier.")
        super().__init__()
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:
            raise RuntimeError("torchvision is required for FERClassifier.") from exc

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        input_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.embedding = nn.Linear(input_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, len(FER2013_LABELS))

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return seven emotion logits and a compact embedding."""
        features = self.backbone(inputs)
        embedding = self.embedding(features)
        logits = self.classifier(embedding)
        return logits, embedding


@dataclass(frozen=True)
class TemporalEmotionSummary:
    """Aggregated victim-state scores and dominant observed emotion."""

    scores: dict[str, float]
    dominant_emotion: str
    confidence: float


class TemporalEmotionAggregator:
    """Map recent FER probabilities to interpretable victim-state dimensions."""

    def __init__(self, window_seconds: float = 10.0, decay: float = 0.8) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1].")
        self.window_seconds = window_seconds
        self.decay = decay
        self._history: list[tuple[float, dict[str, float]]] = []

    def update(self, timestamp: float, probabilities: dict[str, float]) -> TemporalEmotionSummary:
        """Add one emotion prediction and return the current temporal summary."""
        normalized = _normalize_probabilities(probabilities)
        self._history.append((float(timestamp), normalized))
        cutoff = timestamp - self.window_seconds
        self._history = [(time, values) for time, values in self._history if time >= cutoff]

        weighted: dict[str, float] = {}
        total_weight = 0.0
        for time, values in self._history:
            age = max(0.0, timestamp - time)
            weight = self.decay ** (age / max(self.window_seconds, 1e-6))
            total_weight += weight
            for emotion, probability in values.items():
                weighted[emotion] = weighted.get(emotion, 0.0) + weight * probability
        averaged = {
            emotion: value / max(total_weight, 1e-6)
            for emotion, value in weighted.items()
        }

        scores = {
            "fear": _clip(averaged.get("fear", 0.0) + 0.25 * averaged.get("surprise", 0.0)),
            "panic": _clip(
                0.55 * averaged.get("fear", 0.0)
                + 0.30 * averaged.get("surprise", 0.0)
                + 0.15 * averaged.get("angry", 0.0)
            ),
            "confusion": _clip(
                0.55 * averaged.get("neutral", 0.0)
                + 0.30 * averaged.get("surprise", 0.0)
                + 0.15 * averaged.get("sad", 0.0)
            ),
            "compliance": _clip(
                0.55 * averaged.get("neutral", 0.0)
                + 0.30 * averaged.get("happy", 0.0)
                + 0.15 * averaged.get("sad", 0.0)
            ),
        }
        dominant = max(averaged, key=averaged.get, default="unknown")
        return TemporalEmotionSummary(scores=scores, dominant_emotion=dominant, confidence=max(averaged.values(), default=0.0))


class FERModel:
    """Inference wrapper for a local FER checkpoint and temporal aggregator."""

    def __init__(
        self,
        labels: list[str] | None = None,
        checkpoint_path: str = "",
        device: str = "auto",
        embedding_dim: int = 128,
        pretrained: bool = False,
        window_seconds: float = 10.0,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for FER inference.")
        self.labels = labels or list(FER2013_LABELS)
        if len(self.labels) != len(FER2013_LABELS):
            raise ValueError("FER2013 requires exactly seven emotion labels.")
        self.device = _resolve_device(device)
        self.model = FERClassifier(pretrained=pretrained, embedding_dim=embedding_dim).to(self.device).eval()
        self.aggregator = TemporalEmotionAggregator(window_seconds=window_seconds)
        self._ready = False
        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location="cpu")
            self.model.load_state_dict(state.get("state_dict", state))
            self._ready = True

    def predict(
        self,
        face: Any,
        timestamp: float = 0.0,
    ) -> tuple[dict[str, float], np.ndarray, TemporalEmotionSummary]:
        """Predict seven emotions and update temporal victim-state scores."""
        if not self._ready:
            raise RuntimeError("FER checkpoint is not loaded; set visual.fer.model_path.")
        tensor = _preprocess_face(face).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, embedding = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            vector = embedding.squeeze(0).cpu().numpy().astype(np.float32)
        emotions = {label: float(probabilities[index]) for index, label in enumerate(FER2013_LABELS)}
        return emotions, vector, self.aggregator.update(timestamp, emotions)


def _preprocess_face(face: Any) -> torch.Tensor:
    if torch is None:
        raise RuntimeError("PyTorch is required for FER preprocessing.")
    array = np.asarray(face)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Face crop must have shape [height, width, 3].")
    try:
        from PIL import Image
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError("Pillow and torchvision are required for FER preprocessing.") from exc
    image = Image.fromarray(array.astype(np.uint8))
    pipeline = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return pipeline(image)


def _normalize_probabilities(values: dict[str, float]) -> dict[str, float]:
    clipped = {key: max(0.0, float(value)) for key, value in values.items()}
    total = sum(clipped.values())
    return {key: value / total for key, value in clipped.items()} if total else clipped


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _resolve_device(device: str) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for device resolution.")
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
