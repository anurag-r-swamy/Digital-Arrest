"""Modality processing package for VidArrestNet."""

from vidarrestnet.modalities.audio import AudioProcessor, compute_mfcc
from vidarrestnet.modalities.metadata import MetadataProcessor, SessionContext
from vidarrestnet.modalities.transcript import (
    MatchedIndicator,
    SemanticScamDetector,
    TextNormalizer,
    TranscriptSegment,
)
from vidarrestnet.modalities.video import DeepfakeAnalysisResult, VideoProcessor

__all__ = [
    "AudioProcessor",
    "compute_mfcc",
    "MetadataProcessor",
    "SessionContext",
    "SemanticScamDetector",
    "MatchedIndicator",
    "TextNormalizer",
    "TranscriptSegment",
    "VideoProcessor",
    "DeepfakeAnalysisResult",
]
