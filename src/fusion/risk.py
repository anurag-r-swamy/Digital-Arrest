"""Rolling temporal risk smoothing and risk-level thresholds."""

from __future__ import annotations

from collections import deque


class RiskSmoother:
    """Combine EMA and sliding-window average into a rolling 0-100 score."""

    def __init__(self, alpha: float = 0.35, window_size: int = 5) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        self.alpha = alpha
        self.values: deque[float] = deque(maxlen=window_size)
        self.ema = 0.0

    def update(self, score: float) -> float:
        """Update with normalized or percentage score and return 0-100."""
        bounded = max(0.0, min(100.0, float(score) if score > 1.0 else float(score) * 100.0))
        self.ema = bounded if not self.values else self.alpha * bounded + (1.0 - self.alpha) * self.ema
        self.values.append(bounded)
        return float(0.5 * self.ema + 0.5 * sum(self.values) / len(self.values))

    def reset(self) -> None:
        """Clear temporal state."""
        self.values.clear()
        self.ema = 0.0


def risk_level(score: float, medium_threshold: float = 0.45, high_threshold: float = 0.75) -> str:
    """Map normalized or percentage score to Low, Medium, or High."""
    normalized = float(score) / 100.0 if score > 1.0 else float(score)
    if normalized >= high_threshold:
        return "High"
    if normalized >= medium_threshold:
        return "Medium"
    return "Low"
