"""FER inference returning the common BranchOutput contract."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.interfaces import BranchOutput
from src.visual.face_detect import FaceDetection
from src.visual.fer.model import FERModel


def infer(
    face: Any,
    labels: list[str] | None = None,
    config: dict[str, Any] | None = None,
    timestamp: float = 0.0,
) -> BranchOutput:
    """Run FER inference and return temporal victim-state evidence."""
    settings = config or {}
    model_path = str(settings.get("model_path", "")).strip()
    if not model_path:
        return BranchOutput(
            score=0.0,
            embedding=np.zeros(int(settings.get("embedding_dim", 128)), dtype=np.float32),
            labels={},
            explanation="FER checkpoint unavailable (set visual.fer.model_path).",
        )

    detector_output = face
    if isinstance(face, FaceDetection):
        detector_output = face.crop
    model = FERModel(
        labels=labels,
        checkpoint_path=model_path,
        device=str(settings.get("device", "auto")),
        embedding_dim=int(settings.get("embedding_dim", 128)),
        window_seconds=float(settings.get("window_seconds", 10.0)),
    )
    emotions, embedding, summary = model.predict(detector_output, timestamp=timestamp)
    labels_out = {**emotions, **summary.scores, "dominant_emotion": summary.dominant_emotion}
    score = float(max(summary.scores.get("fear", 0.0), summary.scores.get("panic", 0.0)))
    explanation = (
        f"Victim emotion trend: dominant={summary.dominant_emotion}, "
        f"fear={summary.scores.get('fear', 0.0):.2f}, "
        f"panic={summary.scores.get('panic', 0.0):.2f}, "
        f"confusion={summary.scores.get('confusion', 0.0):.2f}, "
        f"compliance={summary.scores.get('compliance', 0.0):.2f}."
    )
    return BranchOutput(score=score, embedding=embedding, labels=labels_out, explanation=explanation)
