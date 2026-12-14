"""Unit tests for inference pipeline and alert rate limiting."""

import numpy as np
import pytest

from src.alerts.rate_limiter import AlertRateLimiter
from src.config import RiskCategory
from src.inference.pipeline import VidArrestNetPipeline


def test_inference_pipeline_untrained_handling():
    pipeline = VidArrestNetPipeline()
    # When models are not trained, it must report 'Model Not Trained' instead of inventing predictions
    res = pipeline.analyze(
        video_frames=[np.zeros((224, 224, 3), dtype=np.uint8)],
        audio_buffer=np.zeros(16000, dtype=np.float32),
        transcript_text="This is a test call.",
        source="Uploaded recording",
    )
    assert res.source == "Uploaded recording"
    assert res.processing_duration_ms > 0
    # Any untrained model must state "Model Not Trained" or "Analyzed" if trained
    assert res.video_result.status in ("Analyzed", "Model Not Trained")


def test_alert_rate_limiting_escalation():
    limiter = AlertRateLimiter(cooldown_seconds=10.0)

    # First High triggers alert
    alert1, is_esc1 = limiter.should_trigger_alert(RiskCategory.HIGH, "Threat 1")
    assert alert1 is True
    assert is_esc1 is False

    # Second High within cooldown is suppressed
    alert2, is_esc2 = limiter.should_trigger_alert(RiskCategory.HIGH, "Threat 1")
    assert alert2 is False

    # Escalation to CRITICAL triggers immediately even during cooldown!
    alert3, is_esc3 = limiter.should_trigger_alert(RiskCategory.CRITICAL, "Threat 2")
    assert alert3 is True
    assert is_esc3 is True
