"""Background loop and scene inference returning BranchOutput."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.interfaces import BranchOutput
from src.visual.background.heuristics import detect_loop
from src.visual.background.model import SceneClassifier


def infer(
    frames: Any,
    config: dict[str, Any] | None = None,
) -> BranchOutput:
    """Return looping and scene evidence as a visual branch output."""
    settings = config or {}
    frame_list = list(frames)
    loop_score = detect_loop(
        frame_list,
        threshold=float(settings.get("periodicity_threshold", 0.7)),
        max_period=int(settings.get("max_period", 30)),
    )
    labels: dict[str, Any] = {"looping_score": loop_score}
    explanation_parts = [f"background loop score={loop_score:.2f}"]
    scene_score = 0.0
    scene_label = "unknown"
    if frame_list and settings.get("model_path"):
        classifier = SceneClassifier(
            model_path=str(settings["model_path"]),
            device=str(settings.get("device", "auto")),
            pretrained=False,
        )
        scene_label, probabilities = classifier.predict(frame_list[-1])
        labels["scene"] = scene_label
        labels["scene_probabilities"] = probabilities
        scene_score = max(probabilities.get("police_station", 0.0), probabilities.get("court", 0.0))
        explanation_parts.append(f"scene={scene_label}")
    else:
        labels["scene"] = scene_label
        explanation_parts.append("scene checkpoint unavailable")

    score = float(np.clip(max(loop_score, 0.5 * loop_score + 0.5 * scene_score), 0.0, 1.0))
    embedding = np.array([loop_score, scene_score, score], dtype=np.float32)
    return BranchOutput(
        score=score,
        embedding=embedding,
        labels=labels,
        explanation="; ".join(explanation_parts) + ".",
    )
