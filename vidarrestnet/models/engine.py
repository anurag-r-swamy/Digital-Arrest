"""Unified detection engine coordinating modalities, baseline rules, and fusion models."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np

from vidarrestnet.config import (
    AppConfig,
    CaptureSourceType,
    ModalityType,
    NotificationConfig,
    RiskLevel,
    ThresholdConfig,
    default_config,
)
from vidarrestnet.modalities.audio import AudioProcessor
from vidarrestnet.modalities.metadata import MetadataProcessor, SessionContext
from vidarrestnet.modalities.transcript import (
    MatchedIndicator,
    SemanticScamDetector,
    TextNormalizer,
)
from vidarrestnet.modalities.video import DeepfakeAnalysisResult, VideoProcessor
from vidarrestnet.models.baseline_rules import BaselineEvaluation, BaselineRuleDetector
from vidarrestnet.models.fusion import FusionInferenceOutput, FusionModelManager

logger = logging.getLogger("vidarrestnet.engine")


@dataclass
class DetectionResult:
    risk_level: RiskLevel
    score: float
    is_probability: bool
    evidence_summary: str
    matched_indicators: List[MatchedIndicator]
    available_modalities: List[ModalityType]
    missing_modalities: List[ModalityType]
    detector_version: str
    processing_duration_ms: float
    recommended_actions: List[str]
    timestamp: str
    is_inconclusive: bool
    should_alert_user: bool = False
    is_critical_escalation: bool = False


class AlertRateLimiter:
    """Manages rate-limiting and deduplication of notifications and overlays.

    Rules:
    - HIGH and CRITICAL results trigger prominent warning.
    - Repeated alerts for same ongoing evidence are rate-limited by cooldown period.
    - A newly detected, materially more severe threat triggers a new warning immediately.
    - Never suppress a CRITICAL alert merely because a previous warning was acknowledged.
    """

    SEVERITY_ORDER = {
        RiskLevel.LOW: 0,
        RiskLevel.INCONCLUSIVE: 0,
        RiskLevel.ERROR: 0,
        RiskLevel.MODERATE: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3,
    }

    def __init__(self, cooldown_seconds: float = 15.0):
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_time: float = 0.0
        self.last_alert_level: RiskLevel = RiskLevel.LOW
        self.last_evidence_hash: int = 0

    def should_trigger_alert(self, current_risk: RiskLevel, current_evidence: str) -> Tuple[bool, bool]:
        """Evaluates whether to pop an alert.

        Returns (should_alert, is_critical_escalation).
        """
        if current_risk not in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            return False, False

        now = time.time()
        curr_severity = self.SEVERITY_ORDER.get(current_risk, 0)
        last_severity = self.SEVERITY_ORDER.get(self.last_alert_level, 0)
        evidence_hash = hash(current_evidence)

        # Rule: Escalation to CRITICAL is never suppressed
        if current_risk == RiskLevel.CRITICAL and self.last_alert_level != RiskLevel.CRITICAL:
            self.last_alert_time = now
            self.last_alert_level = current_risk
            self.last_evidence_hash = evidence_hash
            return True, True

        # Rule: Escalation from lower to higher severity always triggers
        if curr_severity > last_severity:
            self.last_alert_time = now
            self.last_alert_level = current_risk
            self.last_evidence_hash = evidence_hash
            return True, False

        # Rule: Rate-limit repeated alerts of the same or lower severity
        if (now - self.last_alert_time) >= self.cooldown_seconds:
            self.last_alert_time = now
            self.last_alert_level = current_risk
            self.last_evidence_hash = evidence_hash
            return True, False

        # If evidence materially changed even within cooldown, allow trigger
        if evidence_hash != self.last_evidence_hash and (now - self.last_alert_time) >= (self.cooldown_seconds / 2.0):
            self.last_alert_time = now
            self.last_alert_level = current_risk
            self.last_evidence_hash = evidence_hash
            return True, False

        return False, False

    def reset(self) -> None:
        self.last_alert_time = 0.0
        self.last_alert_level = RiskLevel.LOW
        self.last_evidence_hash = 0


class DetectionEngine:
    """Unified engine coordinating input modalities, detection, and alerting."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or default_config
        self.baseline_detector = BaselineRuleDetector(self.config.thresholds)
        self.video_processor = VideoProcessor(
            target_fps=self.config.video.target_fps,
            target_width=self.config.video.target_width,
            target_height=self.config.video.target_height,
            embedding_dim=self.config.video.embedding_dim,
        )
        self.audio_processor = AudioProcessor(
            target_sample_rate=self.config.audio.sample_rate,
            n_mfcc=self.config.audio.n_mfcc,
            embedding_dim=self.config.audio.embedding_dim,
        )
        self.metadata_processor = MetadataProcessor(embedding_dim=self.config.metadata.embedding_dim)
        self.fusion_manager = FusionModelManager(self.config.fusion)
        self.rate_limiter = AlertRateLimiter(self.config.notification.rate_limit_cooldown_sec)

    def analyze(
        self,
        transcript_text: Optional[str] = None,
        video_frame: Optional[np.ndarray] = None,
        audio_buffer: Optional[np.ndarray] = None,
        session_context: Optional[SessionContext] = None,
    ) -> DetectionResult:
        """Processes available modalities and yields an explainable detection result."""
        start_time = time.time()
        timestamp_str = datetime.utcnow().isoformat()

        available_modalities: List[ModalityType] = []
        missing_modalities: List[ModalityType] = []

        # 1. Transcript modality
        if transcript_text and transcript_text.strip():
            available_modalities.append(ModalityType.TRANSCRIPT)
            semantic_emb = self.baseline_detector.semantic_detector.extract_semantic_embedding(transcript_text)
        else:
            missing_modalities.append(ModalityType.TRANSCRIPT)
            semantic_emb = None

        # 2. Video modality
        visual_emb, has_video = self.video_processor.extract_visual_embedding(video_frame)
        if has_video:
            available_modalities.append(ModalityType.VIDEO)
        else:
            missing_modalities.append(ModalityType.VIDEO)
            visual_emb = None

        # 3. Audio modality
        acoustic_emb, has_audio = self.audio_processor.extract_acoustic_embedding(audio_buffer)
        if has_audio:
            available_modalities.append(ModalityType.AUDIO)
        else:
            missing_modalities.append(ModalityType.AUDIO)
            acoustic_emb = None

        # 4. Metadata modality
        if session_context is not None:
            available_modalities.append(ModalityType.METADATA)
            metadata_emb = self.metadata_processor.extract_metadata_embedding(session_context)
        else:
            missing_modalities.append(ModalityType.METADATA)
            metadata_emb = None

        # Check for totally empty input
        if not available_modalities:
            duration_ms = (time.time() - start_time) * 1000.0
            return DetectionResult(
                risk_level=RiskLevel.INCONCLUSIVE,
                score=0.0,
                is_probability=False,
                evidence_summary="No input modalities provided for analysis.",
                matched_indicators=[],
                available_modalities=[],
                missing_modalities=missing_modalities,
                detector_version="VidArrestNet-InputValidator",
                processing_duration_ms=duration_ms,
                recommended_actions=BaselineRuleDetector.RECOMMENDATIONS[RiskLevel.INCONCLUSIVE],
                timestamp=timestamp_str,
                is_inconclusive=True,
                should_alert_user=False,
            )

        # Baseline rule evaluation (always run for transparent explainability)
        baseline_eval: BaselineEvaluation = self.baseline_detector.evaluate_text(transcript_text)

        # If trained multimodal weights are installed, combine with fusion inference
        if self.fusion_manager.is_weights_loaded:
            fusion_out = self.fusion_manager.predict(visual_emb, acoustic_emb, semantic_emb, metadata_emb)
            # Use fusion risk level and calibrated probability
            final_risk = fusion_out.risk_level
            final_score = fusion_out.calibrated_probability or baseline_eval.score
            is_prob = True
            detector_version = "MultimodalFusion-v1.0-Trained"
            evidence = f"{baseline_eval.explanation} [Multimodal class probabilities: {fusion_out.class_probabilities}]"
        else:
            # Fallback to explainable baseline detector
            final_risk = baseline_eval.risk_level
            final_score = baseline_eval.score
            is_prob = False
            detector_version = BaselineRuleDetector.VERSION
            if has_video and not (transcript_text and transcript_text.strip()):
                evidence = (
                    "Video frames active (224x224), but spoken dialogue/transcript is missing. "
                    "Scam indicators (e.g. CBI claims, digital arrest warrants, money transfers, OTPs) "
                    "require spoken audio transcript. Please supply the conversation text (.txt) alongside the video."
                )
            else:
                evidence = baseline_eval.explanation

        duration_ms = (time.time() - start_time) * 1000.0

        # Evaluate rate-limiting for desktop alerts
        should_alert, is_escalation = self.rate_limiter.should_trigger_alert(final_risk, evidence)

        return DetectionResult(
            risk_level=final_risk,
            score=final_score,
            is_probability=is_prob,
            evidence_summary=evidence,
            matched_indicators=baseline_eval.indicators,
            available_modalities=available_modalities,
            missing_modalities=missing_modalities,
            detector_version=detector_version,
            processing_duration_ms=duration_ms,
            recommended_actions=baseline_eval.recommended_actions,
            timestamp=timestamp_str,
            is_inconclusive=baseline_eval.is_inconclusive,
            should_alert_user=should_alert,
            is_critical_escalation=is_escalation,
        )
