"""Models package for VidArrestNet."""

from vidarrestnet.models.baseline_rules import BaselineEvaluation, BaselineRuleDetector
from vidarrestnet.models.checkpoint import CheckpointManager
from vidarrestnet.models.engine import AlertRateLimiter, DetectionEngine, DetectionResult
from vidarrestnet.models.fusion import FusionInferenceOutput, FusionModelManager, MultimodalFusionNet

__all__ = [
    "BaselineRuleDetector",
    "BaselineEvaluation",
    "MultimodalFusionNet",
    "FusionModelManager",
    "FusionInferenceOutput",
    "CheckpointManager",
    "DetectionEngine",
    "DetectionResult",
    "AlertRateLimiter",
]
