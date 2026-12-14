"""Unit tests for text preprocessing, semantic detection, negation, and benign framing."""

import pytest
from vidarrestnet.config import RiskLevel
from vidarrestnet.modalities.transcript import SemanticScamDetector, TextNormalizer
from vidarrestnet.models.baseline_rules import BaselineRuleDetector


def test_text_normalizer():
    raw = "  Hello   WORLD!!  \n\tThis is a TEST.  "
    normalized = TextNormalizer.normalize(raw)
    assert "hello world" in normalized
    assert "this is a test" in normalized


def test_benign_awareness_framing():
    detector = BaselineRuleDetector()
    text = (
        "Welcome to the cybercrime awareness webinar. We are studying digital arrest scams and CBI fraud. "
        "Remember to never share your UPI PIN or transfer money."
    )
    result = detector.evaluate_text(text)
    assert result.is_benign_framing is True
    # The score should be substantially mitigated
    assert result.score < 0.40
    assert result.risk_level in (RiskLevel.LOW, RiskLevel.MODERATE)


def test_negation_handling():
    detector = BaselineRuleDetector()
    text = "Please note that this is NOT a digital arrest and you are NOT under arrest."
    result = detector.evaluate_text(text)
    # The indicators should be flagged as negated
    negated_count = sum(1 for ind in result.indicators if ind.is_negated)
    assert negated_count > 0


def test_quoted_speech():
    detector = BaselineRuleDetector()
    text = 'The newspaper article said "digital arrest scams are increasing" in the city.'
    result = detector.evaluate_text(text)
    quoted_count = sum(1 for ind in result.indicators if ind.is_quoted)
    assert quoted_count > 0


def test_explicit_digital_arrest_threat():
    detector = BaselineRuleDetector()
    text = "You are placed under digital arrest right now. An arrest warrant has been issued."
    result = detector.evaluate_text(text)
    assert result.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert result.score >= 0.55
    categories = {ind.category for ind in result.indicators if not ind.is_negated}
    assert "DIGITAL_ARREST_CLAIM" in categories or "ARREST_LEGAL_THREAT" in categories


def test_credential_theft_critical():
    detector = BaselineRuleDetector()
    text = (
        "DCP from Cyber Crime Cell. Share your 6-digit OTP and your UPI PIN right now "
        "or your bank accounts will be frozen immediately."
    )
    result = detector.evaluate_text(text)
    assert result.risk_level == RiskLevel.CRITICAL
    assert result.score >= 0.75
    categories = {ind.category for ind in result.indicators}
    assert "CREDENTIAL_THEFT" in categories


def test_empty_or_whitespace_transcript():
    detector = BaselineRuleDetector()
    res1 = detector.evaluate_text("")
    assert res1.is_inconclusive is True
    assert res1.risk_level == RiskLevel.INCONCLUSIVE

    res2 = detector.evaluate_text("   \n\t  ")
    assert res2.is_inconclusive is True
    assert res2.risk_level == RiskLevel.INCONCLUSIVE
