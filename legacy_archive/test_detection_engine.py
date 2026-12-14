"""Unit tests for the unified DetectionEngine, rate-limiting, and alerts."""

import time
import numpy as np
import pytest

from vidarrestnet.config import ModalityType, RiskLevel, default_config
from vidarrestnet.models.engine import AlertRateLimiter, DetectionEngine


def test_missing_all_modalities():
    engine = DetectionEngine(default_config)
    result = engine.analyze()
    assert result.is_inconclusive is True
    assert result.risk_level == RiskLevel.INCONCLUSIVE
    assert len(result.available_modalities) == 0
    assert len(result.missing_modalities) == 4
    assert result.should_alert_user is False


def test_partial_modalities():
    engine = DetectionEngine(default_config)
    # Provide only video frame without transcript or audio
    dummy_frame = np.zeros((224, 224, 3), dtype=np.uint8)
    result = engine.analyze(video_frame=dummy_frame)
    assert ModalityType.VIDEO in result.available_modalities
    assert ModalityType.AUDIO in result.missing_modalities
    assert ModalityType.TRANSCRIPT in result.missing_modalities


def test_alert_rate_limiting():
    limiter = AlertRateLimiter(cooldown_seconds=5.0)

    # 1. First HIGH alert triggers
    should_alert, is_esc = limiter.should_trigger_alert(RiskLevel.HIGH, "Threat 1")
    assert should_alert is True
    assert is_esc is False

    # 2. Repeated HIGH alert within cooldown should be suppressed
    should_alert2, _ = limiter.should_trigger_alert(RiskLevel.HIGH, "Threat 1")
    assert should_alert2 is False

    # 3. Escalation to CRITICAL is NEVER suppressed even during cooldown
    should_alert3, is_esc3 = limiter.should_trigger_alert(RiskLevel.CRITICAL, "Threat 2")
    assert should_alert3 is True
    assert is_esc3 is True


def test_full_detection_flow():
    engine = DetectionEngine(default_config)
    text = "CBI officer calling. You are under digital arrest. Transfer the money now."
    frame = np.zeros((224, 224, 3), dtype=np.uint8)
    audio = np.zeros(16000, dtype=np.float32)

    result = engine.analyze(transcript_text=text, video_frame=frame, audio_buffer=audio)
    assert result.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert result.is_inconclusive is False
    assert result.processing_duration_ms > 0
    assert len(result.recommended_actions) > 0
    assert ModalityType.TRANSCRIPT in result.available_modalities
    assert ModalityType.VIDEO in result.available_modalities
    assert ModalityType.AUDIO in result.available_modalities
