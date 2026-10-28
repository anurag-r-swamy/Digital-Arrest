"""Document detection, OCR, and forgery-risk inference."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils.interfaces import BranchOutput
from src.visual.document_ocr.heuristics import (
    DEFAULT_KEYWORDS,
    crop_document,
    detect_document,
    keyword_hits,
    layout_anomaly_score,
)
from src.visual.document_ocr.model import DocumentOCR


def infer(
    frame: Any,
    config: dict[str, Any] | None = None,
) -> BranchOutput:
    """Return document forgery score, matched keywords, embedding, and explanation."""
    settings = config or {}
    keywords = list(settings.get("keywords", DEFAULT_KEYWORDS))
    corners, detection_confidence = detect_document(
        frame,
        min_area_ratio=float(settings.get("min_area_ratio", 0.08)),
    )
    if corners is None:
        return BranchOutput(
            0.0,
            np.zeros(8, dtype=np.float32),
            {"document_detected": False, "keyword_hits": []},
            "No rectangular document or ID was detected.",
        )

    document = crop_document(frame, corners)
    ocr = DocumentOCR(
        languages=list(settings.get("languages", ["en", "hi"])),
        model_storage_directory=settings.get("model_storage_directory"),
        gpu=settings.get("gpu", False),
    )
    text, ocr_results = ocr.read(document)
    hits = keyword_hits(text, keywords)
    anomaly = layout_anomaly_score(document, ocr_results)
    keyword_score = min(1.0, len(hits) / max(1, int(settings.get("keyword_score_cap", 3))))
    score = float(np.clip(0.35 * keyword_score + 0.40 * anomaly["score"] + 0.25 * (1.0 - detection_confidence), 0.0, 1.0))
    labels = {
        "document_detected": True,
        "keyword_hits": hits,
        "ocr_text": text,
        "detection_confidence": detection_confidence,
        **anomaly,
    }
    explanation = (
        f"Document detected; matched keywords: {', '.join(hits) if hits else 'none'}. "
        f"Layout anomaly score={anomaly['score']:.2f}."
    )
    embedding = np.array(
        [
            detection_confidence,
            keyword_score,
            anomaly["score"],
            anomaly["low_resolution"],
            anomaly["font_alignment_inconsistency"],
            anomaly["missing_seal"],
            float(len(hits)),
            score,
        ],
        dtype=np.float32,
    )
    return BranchOutput(score=score, embedding=embedding, labels=labels, explanation=explanation)
