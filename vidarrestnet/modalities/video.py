"""Video processing, frame sampling, visual feature encoding, and deepfake interface."""

from __future__ import annotations

import collections
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger("vidarrestnet.modalities.video")


@dataclass
class DeepfakeAnalysisResult:
    is_analyzed: bool = False
    synthetic_confidence: float = 0.0
    model_name: str = "PlaceholderHeuristicDeepfakeModel"
    notes: str = "Deepfake detection interface is modular. A deepfake result alone does not indicate fraud."


class VideoProcessor:
    """Samples video frames at 5 FPS, resizes to 224x224, and produces visual embeddings."""

    def __init__(
        self,
        target_fps: int = 5,
        target_width: int = 224,
        target_height: int = 224,
        embedding_dim: int = 256,
        cache_size: int = 30,
    ):
        self.target_fps = target_fps
        self.target_width = target_width
        self.target_height = target_height
        self.embedding_dim = embedding_dim
        self._frame_cache: collections.deque[np.ndarray] = collections.deque(maxlen=cache_size)
        self._last_sampled_timestamp: float = 0.0

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resizes frame to 224x224 and normalizes pixel values to [0.0, 1.0]."""
        if frame is None or frame.size == 0:
            return np.zeros((self.target_height, self.target_width, 3), dtype=np.float32)

        # Ensure 3-channel BGR
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        resized = cv2.resize(frame, (self.target_width, self.target_height), interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        return normalized

    def add_frame_if_sampled(self, frame: np.ndarray, timestamp_sec: float) -> bool:
        """Samples frames adhering to the target 5 FPS rate limit."""
        min_interval = 1.0 / max(1, self.target_fps)
        if (timestamp_sec - self._last_sampled_timestamp) >= min_interval:
            preprocessed = self.preprocess_frame(frame)
            self._frame_cache.append(preprocessed)
            self._last_sampled_timestamp = timestamp_sec
            return True
        return False

    def extract_visual_embedding(self, frame: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool]:
        """Extracts a 256-dimensional spatial visual feature vector.

        Returns (embedding_vector, is_valid).
        """
        vec = np.zeros(self.embedding_dim, dtype=np.float32)

        target_frame: Optional[np.ndarray] = None
        if frame is not None and frame.size > 0:
            target_frame = self.preprocess_frame(frame)
        elif len(self._frame_cache) > 0:
            target_frame = self._frame_cache[-1]

        if target_frame is None:
            return vec, False

        try:
            # 1. Color channel statistics (3 channels x 4 statistics = 12 dims)
            mean_c = np.mean(target_frame, axis=(0, 1))
            std_c = np.std(target_frame, axis=(0, 1))
            min_c = np.min(target_frame, axis=(0, 1))
            max_c = np.max(target_frame, axis=(0, 1))
            stats = np.concatenate([mean_c, std_c, min_c, max_c])
            vec[:12] = stats

            # 2. Spatial grid pooling (4x4 grid across 3 channels = 48 dims)
            grid_h, grid_w = self.target_height // 4, self.target_width // 4
            pooled = []
            for i in range(4):
                for j in range(4):
                    patch = target_frame[i * grid_h:(i + 1) * grid_h, j * grid_w:(j + 1) * grid_w]
                    pooled.append(np.mean(patch, axis=(0, 1)))
            grid_features = np.concatenate(pooled)  # 48 dims
            vec[12:60] = grid_features

            # 3. Edge/gradient distribution via Sobel
            gray = cv2.cvtColor((target_frame * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
            sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(sobelx, sobely)

            hist, _ = np.histogram(mag, bins=32, range=(0, 255))
            vec[60:92] = hist.astype(np.float32) / (np.sum(hist) + 1e-6)

            # 4. Motion/temporal difference if recent frames exist in cache
            if len(self._frame_cache) >= 2:
                prev = self._frame_cache[-2]
                diff = np.abs(target_frame - prev)
                diff_hist, _ = np.histogram(diff, bins=32, range=(0.0, 1.0))
                vec[92:124] = diff_hist.astype(np.float32) / (np.sum(diff_hist) + 1e-6)

            # Normalize embedding
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm

            return vec, True
        except Exception as e:
            logger.error(f"Error computing visual embedding: {e}")
            return vec, False

    def analyze_deepfake_indicators(self, frame: np.ndarray) -> DeepfakeAnalysisResult:
        """Replaceable interface for facial manipulation / deepfake analysis.

        Note: Purely a research placeholder interface. An actual deepfake detector requires
        trained model weights. A deepfake result alone must never determine whether a call is a scam.
        """
        return DeepfakeAnalysisResult(
            is_analyzed=False,
            synthetic_confidence=0.0,
            model_name="UninitializedDeepfakeStub",
            notes="No trained deepfake weights loaded. Deepfake detection is optional and strictly non-conclusive.",
        )
