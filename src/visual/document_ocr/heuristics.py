"""Document detection, OCR keyword, and layout anomaly heuristics."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


DEFAULT_KEYWORDS = [
    "arrest warrant",
    "CBI",
    "ED",
    "Supreme Court",
    "police",
    "FIR",
    "digital arrest",
]


def keyword_hits(text: str, keywords: Iterable[str] = DEFAULT_KEYWORDS) -> list[str]:
    """Find configured keywords case-insensitively in OCR output."""
    lowered = text.casefold()
    return [keyword for keyword in keywords if keyword.casefold() in lowered]


def detect_document(frame: Any, min_area_ratio: float = 0.08) -> tuple[np.ndarray | None, float]:
    """Detect the largest quadrilateral document-like contour."""
    cv2 = _opencv()
    image = np.asarray(frame)
    if image.ndim != 3:
        raise ValueError("Frame must have shape [height, width, channels].")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(image.shape[0] * image.shape[1])
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area / max(image_area, 1.0) < min_area_ratio:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            candidates.append((area, polygon.reshape(4, 2).astype(np.float32)))
    if not candidates:
        return None, 0.0
    area, corners = max(candidates, key=lambda item: item[0])
    return corners, min(1.0, area / image_area)


def crop_document(frame: Any, corners: np.ndarray) -> np.ndarray:
    """Perspective-correct a quadrilateral document crop."""
    cv2 = _opencv()
    image = np.asarray(frame)
    ordered = _order_corners(corners)
    width = int(max(np.linalg.norm(ordered[1] - ordered[0]), np.linalg.norm(ordered[2] - ordered[3])))
    height = int(max(np.linalg.norm(ordered[3] - ordered[0]), np.linalg.norm(ordered[2] - ordered[1])))
    if width < 2 or height < 2:
        return image.copy()
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(ordered, target)
    return cv2.warpPerspective(image, matrix, (width, height))


def layout_anomaly_score(image: Any, ocr_results: list[Any] | None = None) -> dict[str, float]:
    """Estimate low resolution, text alignment/font inconsistency, and missing seals."""
    cv2 = _opencv()
    array = np.asarray(image)
    height, width = array.shape[:2]
    low_resolution = 1.0 if min(height, width) < 160 else max(0.0, 1.0 - min(height, width) / 320.0)
    gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY) if array.ndim == 3 else array
    contrast = float(np.std(gray) / 64.0)
    low_contrast = max(0.0, min(1.0, 1.0 - contrast))
    alignment = _alignment_inconsistency(ocr_results or [])
    missing_seal = _missing_seal_score(ocr_results or [], width, height)
    total = float(np.clip(0.30 * low_resolution + 0.25 * low_contrast + 0.25 * alignment + 0.20 * missing_seal, 0.0, 1.0))
    return {
        "score": total,
        "low_resolution": float(low_resolution),
        "font_alignment_inconsistency": float(np.clip((alignment + low_contrast) / 2.0, 0.0, 1.0)),
        "missing_seal": missing_seal,
    }


def _alignment_inconsistency(results: list[Any]) -> float:
    centers: list[float] = []
    heights: list[float] = []
    for result in results:
        if len(result) < 2:
            continue
        points = np.asarray(result[0], dtype=np.float32)
        if points.shape[0] < 4:
            continue
        centers.append(float(points[:, 0].mean()))
        heights.append(float(np.linalg.norm(points[1] - points[0])))
    if len(centers) < 2:
        return 0.5
    center_variance = np.std(centers) / max(np.ptp(centers), 1.0)
    height_variance = np.std(heights) / max(np.mean(heights), 1.0)
    return float(np.clip(0.5 * center_variance + 0.5 * height_variance, 0.0, 1.0))


def _missing_seal_score(results: list[Any], width: int, height: int) -> float:
    """Use circular OCR boxes as a weak seal cue; absence is not proof of forgery."""
    for result in results:
        if len(result) < 2:
            continue
        points = np.asarray(result[0], dtype=np.float32)
        box_width = np.ptp(points[:, 0]) if points.size else 0
        box_height = np.ptp(points[:, 1]) if points.size else 0
        if 0.02 * width < box_width < 0.35 * width and abs(box_width - box_height) < 0.35 * max(box_width, box_height):
            return 0.0
    return 0.6


def _order_corners(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)
    return np.array([points[np.argmin(sums)], points[np.argmin(diffs)], points[np.argmax(sums)], points[np.argmax(diffs)]], dtype=np.float32)


def _opencv() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required for document analysis.") from exc
    return cv2
