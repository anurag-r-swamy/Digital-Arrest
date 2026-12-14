"""Synthetic live-stream adapter for interactive Demo Mode."""

from __future__ import annotations

import time
from typing import Optional
import numpy as np

from vidarrestnet.capture.base import BaseCaptureAdapter, CaptureFrameData
from vidarrestnet.config import CaptureSourceType
from vidarrestnet.demo.scenarios import DemoScenario, generate_synthetic_media


class MockDemoStreamAdapter(BaseCaptureAdapter):
    """Feeds synthetic demo scenarios into the detection pipeline as a simulated live call."""

    def __init__(self, scenario: DemoScenario):
        self.scenario = scenario
        self._is_active = False
        self._start_time = 0.0
        self._frame, self._audio = generate_synthetic_media(scenario)

    def set_scenario(self, scenario: DemoScenario) -> None:
        self.scenario = scenario
        self._frame, self._audio = generate_synthetic_media(scenario)

    def start_capture(self, consent_confirmed: bool) -> bool:
        self._is_active = True
        self._start_time = time.time()
        return True

    def stop_capture(self) -> None:
        self._is_active = False

    def is_active(self) -> bool:
        return self._is_active

    def read_latest(self) -> CaptureFrameData:
        if not self._is_active:
            return CaptureFrameData(timestamp=time.time())

        return CaptureFrameData(
            frame=self._frame,
            audio=self._audio,
            transcript_text=self.scenario.transcript,
            timestamp=time.time(),
        )

    def get_source_type(self) -> CaptureSourceType:
        return CaptureSourceType.DEMO_STREAM

    def get_status_message(self) -> str:
        if not self._is_active:
            return "Demo simulation stopped."
        return f"Streaming Demo Scenario: {self.scenario.title} (Expected: {self.scenario.expected_risk.value})"
