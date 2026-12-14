"""Metadata feature extraction and contextual signal encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from vidarrestnet.config import CaptureSourceType


@dataclass
class SessionContext:
    source_type: CaptureSourceType = CaptureSourceType.NONE
    duration_seconds: float = 0.0
    total_indicators_detected: int = 0
    coercive_request_count: int = 0
    is_video_available: bool = False
    is_audio_available: bool = False
    is_transcript_available: bool = False
    average_latency_ms: float = 0.0


class MetadataProcessor:
    """Encodes session and contextual signals into a 32-dimensional embedding."""

    def __init__(self, embedding_dim: int = 32):
        self.embedding_dim = embedding_dim

    def extract_metadata_embedding(self, ctx: SessionContext) -> np.ndarray:
        """Extracts a 32-dimensional metadata feature vector.

        Contextual features strictly avoid discriminatory IP/location assumptions.
        """
        vec = np.zeros(self.embedding_dim, dtype=np.float32)

        # 1. Modality availability flags (slots 0-2)
        vec[0] = 1.0 if ctx.is_video_available else 0.0
        vec[1] = 1.0 if ctx.is_audio_available else 0.0
        vec[2] = 1.0 if ctx.is_transcript_available else 0.0

        # 2. Source type one-hot encoding (slots 3-9)
        source_order = [
            CaptureSourceType.NONE,
            CaptureSourceType.SCREEN_WINDOW,
            CaptureSourceType.MICROPHONE,
            CaptureSourceType.SYSTEM_AUDIO_LOOPBACK,
            CaptureSourceType.FILE_INPUT,
            CaptureSourceType.TRANSCRIPT_MANUAL,
            CaptureSourceType.DEMO_STREAM,
        ]
        for idx, st in enumerate(source_order):
            if ctx.source_type == st:
                vec[3 + idx] = 1.0

        # 3. Temporal dynamics (slots 10-12)
        # Scaled duration (0 to 1 hour max)
        vec[10] = min(1.0, ctx.duration_seconds / 3600.0)
        # Total indicator density
        vec[11] = min(1.0, float(ctx.total_indicators_detected) / 20.0)
        # Coercive frequency per minute
        if ctx.duration_seconds > 5.0:
            freq_per_min = (ctx.coercive_request_count / (ctx.duration_seconds / 60.0))
            vec[12] = min(1.0, freq_per_min / 10.0)
        else:
            vec[12] = 0.0

        # 4. Latency / health signal (slot 13)
        vec[13] = min(1.0, ctx.average_latency_ms / 1000.0)

        # Normalize embedding
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        return vec
