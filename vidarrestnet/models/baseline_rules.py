"""Explainable baseline rule detector for digital arrest scam indicators."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

from vidarrestnet.config import RiskLevel, ThresholdConfig
from vidarrestnet.modalities.transcript import MatchedIndicator, SemanticScamDetector


@dataclass
class BaselineEvaluation:
    risk_level: RiskLevel
    score: float
    indicators: List[MatchedIndicator]
    explanation: str
    recommended_actions: List[str]
    is_benign_framing: bool
    is_inconclusive: bool


class BaselineRuleDetector:
    """Deterministic, explainable rule engine for detecting digital arrest scam indicators."""

    VERSION = "RuleEngine-v1.0-Explainable"

    RECOMMENDATIONS = {
        RiskLevel.CRITICAL: [
            "CRITICAL WARNING: DO NOT transfer any money or liquidate financial assets.",
            "DO NOT disclose OTPs, passwords, UPI PINs, or banking details to anyone on video.",
            "DO NOT install remote-access software (AnyDesk, TeamViewer, QuickSupport) or share your screen.",
            "Hang up the call immediately. Legitimate law enforcement never conducts arrests or trials over video calls.",
            "Verify independently by calling the official cybercrime helpline (1930 in India) or visiting your local police station.",
        ],
        RiskLevel.HIGH: [
            "POSSIBLE DIGITAL ARREST SCAM DETECTED.",
            "Pause the interaction immediately and DO NOT make any payments or security deposits.",
            "Law enforcement agencies (CBI, Police, ED) do NOT issue arrest warrants or demand money via video calls.",
            "Do not agree to stay in a closed room or keep your camera on under coercion.",
            "Consult a trusted family member or contact official emergency services directly.",
        ],
        RiskLevel.MODERATE: [
            "Moderate suspicion detected: suspicious authority claims or unusual urgency.",
            "Exercise caution: verify the caller's identity through independent, official channels.",
            "Never reveal sensitive personal or financial information.",
        ],
        RiskLevel.LOW: [
            "No significant digital arrest indicators detected.",
            "Standard vigilance advised during video calls.",
        ],
        RiskLevel.INCONCLUSIVE: [
            "Insufficient input received or media capture inconclusive.",
            "Unable to determine call safety. Never assume an unmonitored call is safe.",
        ],
    }

    def __init__(self, thresholds: Optional[ThresholdConfig] = None):
        self.thresholds = thresholds or ThresholdConfig()
        self.semantic_detector = SemanticScamDetector()

    def evaluate_text(self, text: Optional[str]) -> BaselineEvaluation:
        """Evaluates transcript text and produces an explainable threat assessment."""
        if text is None or not text.strip():
            return BaselineEvaluation(
                risk_level=RiskLevel.INCONCLUSIVE,
                score=0.0,
                indicators=[],
                explanation="No transcript or spoken text available for analysis.",
                recommended_actions=self.RECOMMENDATIONS[RiskLevel.INCONCLUSIVE],
                is_benign_framing=False,
                is_inconclusive=True,
            )

        indicators, score, is_benign = self.semantic_detector.analyze(text)

        # Active indicators (excluding negated or quoted statements)
        active_indicators = [ind for ind in indicators if not ind.is_negated and not ind.is_quoted]
        active_categories = {ind.category for ind in active_indicators}

        # Determine risk level based on score, categories, and thresholds
        if is_benign and score < self.thresholds.moderate_upper:
            risk_level = RiskLevel.LOW
            explanation = (
                f"Benign context detected (educational, awareness, or research framing). "
                f"Score: {score:.2f}."
            )
        elif score >= self.thresholds.high_upper or (
            len(active_categories) >= self.thresholds.critical_min_indicators and
            ("CREDENTIAL_THEFT" in active_categories or "FINANCIAL_PAYMENT_DEMAND" in active_categories) and
            ("DIGITAL_ARREST_CLAIM" in active_categories or "LAW_ENFORCEMENT_IMPERSONATION" in active_categories)
        ):
            risk_level = RiskLevel.CRITICAL
            matched_descs = [f"{ind.category} ('{ind.matched_text}')" for ind in active_indicators[:4]]
            explanation = (
                f"CRITICAL COERCION DETECTED: Score {score:.2f}. "
                f"High-risk convergence of: {', '.join(matched_descs)}."
            )
        elif score >= self.thresholds.moderate_upper or "DIGITAL_ARREST_CLAIM" in active_categories:
            risk_level = RiskLevel.HIGH
            matched_descs = [f"{ind.category} ('{ind.matched_text}')" for ind in active_indicators[:3]]
            explanation = (
                f"SUSPICIOUS DIGITAL ARREST INDICATORS: Score {score:.2f}. "
                f"Detected: {', '.join(matched_descs)}."
            )
        elif score >= self.thresholds.low_upper or len(active_categories) > 0:
            risk_level = RiskLevel.MODERATE
            explanation = (
                f"MODERATE SUSPICION: Score {score:.2f}. "
                f"Contains isolated suspicious phrases: {', '.join([i.matched_text for i in active_indicators[:2]])}."
            )
        else:
            risk_level = RiskLevel.LOW
            explanation = f"No digital arrest scam patterns identified. Score: {score:.2f}."

        recommended = self.RECOMMENDATIONS.get(risk_level, self.RECOMMENDATIONS[RiskLevel.LOW])

        return BaselineEvaluation(
            risk_level=risk_level,
            score=score,
            indicators=indicators,
            explanation=explanation,
            recommended_actions=recommended,
            is_benign_framing=is_benign,
            is_inconclusive=False,
        )
