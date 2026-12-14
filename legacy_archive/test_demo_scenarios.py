"""Unit tests verifying all 8 synthetic demo scenarios."""

import pytest

from vidarrestnet.config import RiskLevel
from vidarrestnet.demo.scenarios import (
    DEMO_SCENARIOS,
    generate_synthetic_media,
    get_scenario_by_id,
)
from vidarrestnet.models.baseline_rules import BaselineRuleDetector


def test_scenario_count_and_ids():
    assert len(DEMO_SCENARIOS) >= 8
    ids = [s.scenario_id for s in DEMO_SCENARIOS]
    assert len(ids) == len(set(ids))  # unique IDs


def test_get_scenario_by_id():
    s = get_scenario_by_id("scenario_1_routine_meeting")
    assert s is not None
    assert s.expected_risk == RiskLevel.LOW

    s_none = get_scenario_by_id("non_existent_id")
    assert s_none is None


def test_synthetic_media_generation():
    for s in DEMO_SCENARIOS:
        frame, audio = generate_synthetic_media(s)
        assert frame.shape == (224, 224, 3)
        assert len(audio) == 16000  # 1 sec at 16kHz


def test_scenarios_evaluated_by_baseline():
    detector = BaselineRuleDetector()
    for s in DEMO_SCENARIOS:
        res = detector.evaluate_text(s.transcript)
        assert res.is_inconclusive is False
        assert len(res.recommended_actions) > 0
        if s.expected_risk == RiskLevel.CRITICAL:
            assert res.risk_level == RiskLevel.CRITICAL
        elif s.expected_risk == RiskLevel.LOW:
            assert res.risk_level == RiskLevel.LOW
