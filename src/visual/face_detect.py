"""MTCNN face detection with largest-face selection and landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    """Detected face crop, bounding box, and five-point landmarks."""

    crop: np.ndarray
    box: tuple[float, float, float, float]
    landmarks: np.ndarray | None
    confidence: float


class FaceDetector:
    """Lazy facenet-pytorch MTCNN detector."""

    def __init__(
        self,
        min_face_size: int = 40,
        keep_all: bool = True,
        device: str = "auto",
        margin: int = 0,
    ) -> None:
        self.min_face_size = min_face_size
        self.keep_all = keep_all
        self.margin = margin
        self.device = _resolve_device(device)
        self._detector: Any | None = None

    def _ensure_detector(self) -> Any:
        if self._detector is not None:
            return self._detector
        try:
            from facenet_pytorch import MTCNN
        except ImportError as exc:
            raise RuntimeError("facenet-pytorch is required for face detection.") from exc
        self._detector = MTCNN(
            image_size=160,
            margin=self.margin,
            min_face_size=self.min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            select_largest=False,
            keep_all=self.keep_all,
            device=self.device,
        )
        return self._detector

    def detect(self, frame: Any) -> FaceDetection | None:
        """Return the largest detected face crop and aligned landmarks."""
        image = _as_rgb_array(frame)
        detector = self._ensure_detector()
        boxes, probabilities, landmarks = detector.detect(image, landmarks=True)
        if boxes is None or len(boxes) == 0:
            return None

        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        index = int(np.argmax(areas))
        box = tuple(float(value) for value in boxes[index])
        x1, y1, x2, y2 = _clip_box(box, image.shape[1], image.shape[0])
        crop = image[y1:y2, x1:x2].copy()
        selected_landmarks = None if landmarks is None else np.asarray(landmarks[index], dtype=np.float32)
        confidence = float(probabilities[index]) if probabilities is not None else 0.0
        return FaceDetection(crop=crop, box=box, landmarks=selected_landmarks, confidence=confidence)


def detect_faces(frame: Any, config: dict[str, Any] | None = None) -> FaceDetection | None:
    """Detect and return the largest face using configured MTCNN settings."""
    settings = config or {}
    return FaceDetector(
        min_face_size=int(settings.get("min_face_size", 40)),
        keep_all=bool(settings.get("keep_all", True)),
        device=str(settings.get("device", "auto")),
        margin=int(settings.get("margin", 0)),
    ).detect(frame)


def _as_rgb_array(frame: Any) -> np.ndarray:
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Frame must have shape [height, width, 3].")
    # OpenCV frames are BGR; callers can pass RGB by setting frame_color='rgb'
    # in a future adapter. MTCNN accepts RGB arrays, so convert the pipeline default.
    return array[:, :, ::-1].copy()


def _clip_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        max(0, min(width, int(round(x1)))),
        max(0, min(height, int(round(y1)))),
        max(0, min(width, int(round(x2)))),
        max(0, min(height, int(round(y2)))),
    )


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
