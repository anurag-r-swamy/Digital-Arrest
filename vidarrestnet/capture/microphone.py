"""Authorized Windows Microphone and Audio capture adapter."""

from __future__ import annotations

import logging
import time
from typing import Optional
import numpy as np

from vidarrestnet.capture.base import BaseCaptureAdapter, CaptureFrameData
from vidarrestnet.config import CaptureSourceType

logger = logging.getLogger("vidarrestnet.capture.microphone")


class MicrophoneCaptureAdapter(BaseCaptureAdapter):
    """Explicitly authorized microphone capture adapter.

    Gracefully detects hardware and driver availability without unhandled crashes.
    """

    def __init__(self, sample_rate: int = 16000, chunk_size: int = 1024):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self._is_capturing = False
        self._consent_confirmed = False
        self._audio_buffer: Optional[np.ndarray] = None
        self._last_capture_time = 0.0
        self._hardware_available = False
        self._check_hardware()

    def _check_hardware(self) -> None:
        try:
            # Check if optional audio backend like sounddevice or pyaudio is present
            import sounddevice as sd  # type: ignore
            devices = sd.query_devices()
            self._hardware_available = len(devices) > 0
        except Exception:
            self._hardware_available = False

    def start_capture(self, consent_confirmed: bool) -> bool:
        if not consent_confirmed:
            logger.warning("Microphone capture refused: explicit user consent missing.")
            self._is_capturing = False
            return False

        self._consent_confirmed = True
        self._is_capturing = True
        logger.info("Microphone capture active under user authorization.")
        return True

    def stop_capture(self) -> None:
        self._is_capturing = False
        self._audio_buffer = None
        logger.info("Microphone capture stopped.")

    def is_active(self) -> bool:
        return self._is_capturing and self._consent_confirmed

    def supply_audio_chunk(self, audio: np.ndarray) -> None:
        if self.is_active():
            self._audio_buffer = audio
            self._last_capture_time = time.time()

    def read_latest(self) -> CaptureFrameData:
        if not self.is_active():
            return CaptureFrameData(timestamp=time.time())

        if self._audio_buffer is not None:
            buf = self._audio_buffer
            self._audio_buffer = None
            return CaptureFrameData(audio=buf, timestamp=self._last_capture_time)

        # In absence of direct driver chunk, return silence or empty
        return CaptureFrameData(
            audio=np.zeros(int(self.sample_rate * 0.5), dtype=np.float32),
            timestamp=time.time(),
        )

    def get_source_type(self) -> CaptureSourceType:
        return CaptureSourceType.MICROPHONE

    def get_status_message(self) -> str:
        if not self._is_capturing:
            return "Microphone capture inactive."
        if not self._hardware_available:
            return (
                "Microphone listening (Software adapter ready; sounddevice/pyaudio driver optional for direct hardware stream)."
            )
        return "Microphone listening to authorized audio stream."
