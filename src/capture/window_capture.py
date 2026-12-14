"""Authorized Windows screen and window region capture."""

from __future__ import annotations

import logging
import time
from typing import Optional
import cv2
import numpy as np

logger = logging.getLogger("capture.window")


class WindowCaptureService:
    """Captures video frames from an authorized user window or screen region."""

    def __init__(self, target_fps: int = 5, target_size: int = 224):
        self.target_fps = target_fps
        self.target_size = target_size
        self.is_active = False
        self._last_frame: Optional[np.ndarray] = None
        self._last_time = 0.0

    def start(self) -> bool:
        self.is_active = True
        logger.info("Window capture service started.")
        return True

    def stop(self) -> None:
        self.is_active = False
        self._last_frame = None
        logger.info("Window capture service stopped.")

    def supply_frame(self, frame: np.ndarray) -> None:
        if self.is_active:
            self._last_frame = frame
            self._last_time = time.time()

    def get_latest_frame(self) -> Optional[np.ndarray]:
        if not self.is_active:
            return None
        if self._last_frame is not None:
            return cv2.resize(self._last_frame, (self.target_size, self.target_size))
        # Standby active frame indicator
        placeholder = np.zeros((self.target_size, self.target_size, 3), dtype=np.uint8)
        placeholder[:, :, 0] = 40
        placeholder[:, :, 1] = 40
        placeholder[:, :, 2] = 40
        return placeholder
