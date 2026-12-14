"""Authorized Windows Screen and Window capture adapter."""

from __future__ import annotations

import logging
import time
from typing import Optional
import numpy as np

from vidarrestnet.capture.base import BaseCaptureAdapter, CaptureFrameData
from vidarrestnet.config import CaptureSourceType

logger = logging.getLogger("vidarrestnet.capture.screen")


class WindowScreenCaptureAdapter(BaseCaptureAdapter):
    """Captures frames from an explicitly user-selected screen region or window.

    Explicit Limitations Disclosed:
    - Capturing a user-selected window does NOT verify whether a genuine video call is underway.
    - Does not intercept encrypted network traffic or caller identities.
    """

    def __init__(self, target_window_title: Optional[str] = None):
        self.target_window_title = target_window_title
        self._is_capturing = False
        self._consent_confirmed = False
        self._latest_frame: Optional[np.ndarray] = None
        self._last_capture_time = 0.0

    def start_capture(self, consent_confirmed: bool) -> bool:
        if not consent_confirmed:
            logger.warning("Screen capture refused: User consent was not explicitly confirmed.")
            self._is_capturing = False
            return False

        self._consent_confirmed = True
        self._is_capturing = True
        logger.info("Authorized screen capture initiated.")
        return True

    def stop_capture(self) -> None:
        self._is_capturing = False
        self._latest_frame = None
        logger.info("Screen capture stopped.")

    def is_active(self) -> bool:
        return self._is_capturing and self._consent_confirmed

    def supply_captured_frame(self, frame: np.ndarray) -> None:
        """Allows GUI or platform grabber to deliver the authorized screen buffer."""
        if self.is_active():
            self._latest_frame = frame
            self._last_capture_time = time.time()

    def read_latest(self) -> CaptureFrameData:
        if not self.is_active():
            return CaptureFrameData(timestamp=time.time())

        # If a frame was supplied, return it
        if self._latest_frame is not None:
            return CaptureFrameData(frame=self._latest_frame, timestamp=self._last_capture_time)

        # Fallback placeholder frame indicating active capture
        placeholder = np.zeros((224, 224, 3), dtype=np.uint8)
        placeholder[:, :, 0] = 60
        placeholder[:, :, 1] = 60
        placeholder[:, :, 2] = 60
        return CaptureFrameData(frame=placeholder, timestamp=time.time())

    def get_source_type(self) -> CaptureSourceType:
        return CaptureSourceType.SCREEN_WINDOW

    def get_status_message(self) -> str:
        if not self._is_capturing:
            return "Screen capture stopped (inactive)."
        return (
            "Screen/Window capture active with explicit user consent. "
            "(Limitation: Does not verify remote caller authenticity or application identity)."
        )
