"""Multimodal safety rules and explanations."""

from __future__ import annotations

from collections.abc import Mapping


def high_risk_requires_agreement(
    scores: Mapping[str, float],
    thresholds: Mapping[str, float] | float,
    minimum: int = 2,
) -> bool:
    """Require at least ``minimum`` modalities to exceed their thresholds."""
    count = 0
    for name, score in scores.items():
        threshold = thresholds.get(name, 0.75) if isinstance(thresholds, Mapping) else thresholds
        count += int(float(score) >= float(threshold))
    return count >= minimum


def apply_risk_rule(
    fused_score: float,
    modality_scores: Mapping[str, float],
    thresholds: Mapping[str, float] | float = 0.75,
    minimum_modalities: int = 2,
    high_threshold: float = 0.75,
) -> tuple[float, str, bool]:
    """Apply the two-modality High-risk guard and return score, level, applied flag."""
    normalized = fused_score / 100.0 if fused_score > 1.0 else fused_score
    agreement = high_risk_requires_agreement(modality_scores, thresholds, minimum_modalities)
    high = normalized >= high_threshold and agreement
    if high:
        return float(normalized), "High", True
    if normalized >= 0.45:
        return float(normalized), "Medium", False
    return float(normalized), "Low", False


def build_explanation(
    fused_score: float,
    modality_scores: Mapping[str, float],
    modality_explanations: Mapping[str, str] | None = None,
    level: str | None = None,
) -> str:
    """Build a transparent explanation from branch evidence and rule status."""
    score = fused_score / 100.0 if fused_score > 1.0 else fused_score
    parts = [f"Fused risk score={score * 100.0:.1f}/100"]
    if level:
        parts.append(f"level={level}")
    for name, value in modality_scores.items():
        parts.append(f"{name}={float(value) * 100.0:.1f}/100")
    if modality_explanations:
        details = [text for text in modality_explanations.values() if text]
        if details:
            parts.append("Evidence: " + " ".join(details))
    return ". ".join(parts) + "."
