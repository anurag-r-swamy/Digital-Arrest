"""OpenCV warning overlay for local live/video presentation."""

from __future__ import annotations

from typing import Any

from src.alerts.explanations import WARNING_TEXT


def warning_text() -> str:
    """Return the standard user safety warning."""
    return WARNING_TEXT


def show_overlay(enabled: bool = True) -> str | None:
    """Return warning content for a UI layer when enabled."""
    return WARNING_TEXT if enabled else None


def draw_risk_overlay(
    frame: Any,
    score: float,
    level: str,
    *,
    enabled: bool = True,
    warning: str = WARNING_TEXT,
) -> Any:
    """Draw a risk bar and High-risk warning banner on a BGR frame."""
    if not enabled:
        return frame
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for drawing the alert overlay.") from exc
    output = frame.copy()
    height, width = output.shape[:2]
    normalized = max(0.0, min(100.0, float(score))) / 100.0
    color = (0, 180, 0) if level == "Low" else (0, 190, 255) if level == "Medium" else (0, 0, 220)
    bar_left, bar_top = 20, max(35, height - 45)
    bar_width, bar_height = max(120, min(360, width - 40)), 22
    cv2.rectangle(output, (bar_left, bar_top), (bar_left + bar_width, bar_top + bar_height), (60, 60, 60), -1)
    cv2.rectangle(
        output,
        (bar_left, bar_top),
        (bar_left + int(bar_width * normalized), bar_top + bar_height),
        color,
        -1,
    )
    cv2.putText(
        output,
        f"Risk: {score:.1f}/100 ({level})",
        (bar_left, bar_top - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    if level == "High":
        banner_height = 72
        overlay = output.copy()
        cv2.rectangle(overlay, (0, 0), (width, banner_height), (0, 0, 160), -1)
        output = cv2.addWeighted(overlay, 0.88, output, 0.12, 0)
        cv2.putText(output, "POSSIBLE DIGITAL ARREST SCAM", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(output, "Real police do not arrest over video calls or ask for money.", (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return output
