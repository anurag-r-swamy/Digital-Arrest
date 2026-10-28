"""Lightweight looping-video detection using frame-difference autocorrelation."""

from __future__ import annotations

from typing import Any

import numpy as np


def detect_loop(
    frames: Any,
    threshold: float = 0.7,
    max_period: int | None = None,
) -> float:
    """Return a 0-1 loop score based on periodic frame-difference autocorrelation."""
    array = np.asarray(list(frames) if not isinstance(frames, np.ndarray) else frames)
    if array.ndim < 4 or array.shape[0] < 5:
        return 0.0
    grayscale = array.astype(np.float32).mean(axis=-1)
    differences = np.mean(np.abs(np.diff(grayscale, axis=0)), axis=tuple(range(1, grayscale.ndim)))
    differences = differences - differences.mean()
    if np.std(differences) < 1e-6:
        return 0.0
    normalized = differences / differences.std()
    upper_period = min(max_period or len(normalized) // 2, len(normalized) // 2)
    if upper_period < 2:
        return 0.0
    correlations = []
    for period in range(1, upper_period + 1):
        left = normalized[:-period]
        right = normalized[period:]
        correlations.append(float(np.mean(left * right)))
    best = max(correlations, default=0.0)
    return float(np.clip((best - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0))
