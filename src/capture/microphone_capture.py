"""Authorized microphone audio stream capture."""

from __future__ import annotations

import logging
import time
from typing import Optional
import numpy as np

logger = logging.getLogger("capture.microphone")


class MicrophoneCaptureService:
    """Listens to authorized microphone streams without blocking."""

    def __init__(self, sample_rate: int = 16000, chunk_duration_sec: float = 3.0):
        self.sample_rate = sample_rate
        self.chunk_duration_sec = chunk_duration_sec
        self.is_active = False
        self._buffer: Optional[np.ndarray] = None
        self._last_time = 0.0

    def start(self) -> bool:
        self.is_active = True
        logger.info("Microphone capture started.")
        return True

    def stop(self) -> None:
        self.is_active = False
        self._buffer = None
        logger.info("Microphone capture stopped.")

    def supply_audio(self, audio: np.ndarray) -> None:
        if self.is_active:
            self._buffer = audio
            self._last_time = time.time()

    def get_latest_audio(self) -> Optional[np.ndarray]:
        if not self.is_active:
            return None
        if self._buffer is not None:
            buf = self._buffer
            self._buffer = None
            return buf
        # Return silence buffer when listening
        return np.zeros(int(self.sample_rate * self.chunk_duration_sec), dtype=np.float32)
