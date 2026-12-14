"""Unit tests for capture adapters and authorization guardrails."""

from pathlib import Path
import numpy as np
import pytest

from vidarrestnet.capture.file_input import FileInputAdapter
from vidarrestnet.capture.microphone import MicrophoneCaptureAdapter
from vidarrestnet.capture.mock_stream import MockDemoStreamAdapter
from vidarrestnet.capture.screen import WindowScreenCaptureAdapter
from vidarrestnet.config import CaptureSourceType
from vidarrestnet.demo.scenarios import DEMO_SCENARIOS


def test_screen_adapter_consent_enforcement():
    adapter = WindowScreenCaptureAdapter()
    # Refuse capture without explicit consent confirmation
    started_no_consent = adapter.start_capture(consent_confirmed=False)
    assert started_no_consent is False
    assert adapter.is_active() is False

    started_with_consent = adapter.start_capture(consent_confirmed=True)
    assert started_with_consent is True
    assert adapter.is_active() is True
    assert adapter.get_source_type() == CaptureSourceType.SCREEN_WINDOW

    adapter.stop_capture()
    assert adapter.is_active() is False


def test_microphone_adapter_lifecycle():
    adapter = MicrophoneCaptureAdapter()
    assert adapter.start_capture(consent_confirmed=False) is False

    assert adapter.start_capture(consent_confirmed=True) is True
    assert adapter.is_active() is True

    chunk = adapter.read_latest()
    assert chunk.audio is not None

    adapter.stop_capture()
    assert adapter.is_active() is False


def test_file_input_adapter(tmp_path: Path):
    sample_text = "This is a recorded trial transcript for research."
    tf = tmp_path / "test_transcript.txt"
    tf.write_text(sample_text, encoding="utf-8")

    adapter = FileInputAdapter(transcript_path=str(tf))
    adapter.start_capture(consent_confirmed=True)
    assert adapter.is_active() is True

    data = adapter.read_latest()
    assert data.transcript_text == sample_text

    adapter.stop_capture()
    assert adapter.is_active() is False


def test_demo_stream_adapter():
    scenario = DEMO_SCENARIOS[0]
    adapter = MockDemoStreamAdapter(scenario)
    assert adapter.start_capture(consent_confirmed=True) is True
    assert adapter.is_active() is True
    assert adapter.get_source_type() == CaptureSourceType.DEMO_STREAM

    data = adapter.read_latest()
    assert data.frame is not None
    assert data.audio is not None
    assert data.transcript_text == scenario.transcript

    adapter.stop_capture()
    assert adapter.is_active() is False
