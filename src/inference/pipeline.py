"""Unified multimodal inference pipeline coordinating all four models."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from src.alerts.rate_limiter import AlertRateLimiter
from src.config import INT_TO_EMOTION, RiskCategory, app_config
from src.data.validators import INT_TO_LABEL
from src.fusion.fusion_model import MultimodalFusionClassifier
from src.inference.readiness import ModelReadinessManager
from src.preprocessing.audio_processor import AudioProcessor
from src.preprocessing.speech_transcriber import SpeechTranscriber
from src.preprocessing.text_processor import TextProcessor
from src.preprocessing.video_processor import VideoProcessor
from src.training.audio_model import AudioScamClassifier
from src.training.transcript_model import TranscriptScamClassifier
from src.training.video_model import VideoScamClassifier

logger = logging.getLogger("inference.pipeline")


@dataclass
class SingleModalityResult:
    modality: str
    status: str  # "Analyzed", "Unavailable", "Model Not Trained"
    prediction_label: str = "Unavailable"
    confidence_pct: Optional[float] = None
    scam_risk_prob: Optional[float] = None
    indicators: List[str] = field(default_factory=list)


@dataclass
class ComprehensiveAnalysisResult:
    source: str  # "Live video call" or "Uploaded recording"
    start_time: str
    end_time: str
    processing_duration_ms: float
    recording_duration_sec: Optional[float]

    # Individual models
    video_result: SingleModalityResult
    audio_result: SingleModalityResult
    transcript_result: SingleModalityResult

    # Fusion model
    fusion_status: str  # "Analyzed", "Unavailable", "Model Not Trained"
    final_prediction: str
    final_confidence_pct: Optional[float]
    final_scam_prob: Optional[float]
    final_risk_category: RiskCategory

    # Evidence & advice
    combined_evidence: List[str]
    recommended_actions: List[str]
    model_versions: Dict[str, str]

    # Alert triggering
    should_alert: bool = False
    is_critical_escalation: bool = False

    # Emotion Classification & Auto-Transcription
    detected_emotion: str = "Unavailable"
    emotion_confidence_pct: Optional[float] = None
    detected_video_emotion: str = "Unavailable"
    video_emotion_confidence_pct: Optional[float] = None
    transcribed_text: Optional[str] = None


class VidArrestNetPipeline:
    """End-to-end inference pipeline for video, audio, transcript, and multimodal fusion."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.v_proc = VideoProcessor()
        self.a_proc = AudioProcessor()
        self.t_proc = TextProcessor()
        self.transcriber = SpeechTranscriber()

        # Load vocab for text model if available
        vocab_p = app_config.models_dir / "transcript" / "vocab.json"
        if vocab_p.exists():
            try:
                with open(vocab_p, "r", encoding="utf-8") as f:
                    self.t_proc.vocab = json.load(f)
            except Exception:
                pass

        self.rate_limiter = AlertRateLimiter()
        self._live_actionable_streak: int = 0

    def _load_model(self, model_type: str) -> Optional[torch.nn.Module]:
        weights_p = app_config.models_dir / model_type / "model.pt"
        if not weights_p.exists():
            return None

        try:
            if model_type in ("video", "emotion_video"):
                m = VideoScamClassifier(app_config.video).to(self.device)
            elif model_type in ("audio", "emotion_audio"):
                m = AudioScamClassifier(app_config.audio).to(self.device)
            elif model_type == "transcript":
                m = TranscriptScamClassifier(app_config.transcript).to(self.device)
            else:  # fusion
                m = MultimodalFusionClassifier(app_config.fusion).to(self.device)

            state = torch.load(weights_p, map_location=self.device)
            m.load_state_dict(state.get("model_state_dict", state))
            m.eval()
            return m
        except Exception as e:
            logger.warning(f"Failed to load {model_type} model: {e}")
            return None

    def analyze(
        self,
        video_frames: Optional[List[np.ndarray]] = None,
        audio_buffer: Optional[np.ndarray] = None,
        transcript_text: Optional[str] = None,
        source: str = "Uploaded recording",
        recording_duration_sec: Optional[float] = None,
        auto_transcribe: bool = True,
    ) -> ComprehensiveAnalysisResult:
        start_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        t0 = time.time()

        # Auto-transcribe audio if transcript is not supplied and auto_transcribe is enabled
        transcribed_text: Optional[str] = None
        if (not transcript_text or not transcript_text.strip()) and auto_transcribe and audio_buffer is not None and len(audio_buffer) > 0:
            transcribed_text = self.transcriber.transcribe(audio_buffer)
            if transcribed_text:
                transcript_text = transcribed_text

        # 1. Video Model Inference
        v_model = self._load_model("video")
        v_emb: Optional[torch.Tensor] = None
        if v_model is None:
            v_res = SingleModalityResult(modality="Video", status="Model Not Trained")
        elif video_frames is None or len(video_frames) == 0:
            v_res = SingleModalityResult(modality="Video", status="Unavailable")
        else:
            try:
                # Preprocess frames to tensor (1, T, 3, 224, 224)
                processed = [self.v_proc.preprocess_frame(f) for f in video_frames[:self.v_proc.num_frames]]
                while len(processed) < self.v_proc.num_frames:
                    processed.append(processed[-1])
                t_frames = np.stack(processed, axis=0)
                t_frames = np.transpose(t_frames, (0, 3, 1, 2))  # (T, C, H, W)
                v_tensor = torch.tensor(t_frames, dtype=torch.float32, device=self.device).unsqueeze(0)

                with torch.no_grad():
                    logits, v_emb = v_model(v_tensor)
                    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                    pred_idx = int(probs.argmax())
                    v_res = SingleModalityResult(
                        modality="Video",
                        status="Analyzed",
                        prediction_label=INT_TO_LABEL[pred_idx],
                        confidence_pct=float(probs[pred_idx] * 100.0),
                        scam_risk_prob=float(probs[2] + probs[3]),
                        indicators=["Visual frame motion & spatial features analyzed by trained vision model."],
                    )
            except Exception as e:
                v_res = SingleModalityResult(modality="Video", status=f"Error: {e}")

        # 2. Audio Model Inference
        a_model = self._load_model("audio")
        a_emb: Optional[torch.Tensor] = None
        if a_model is None:
            a_res = SingleModalityResult(modality="Audio", status="Model Not Trained")
        elif audio_buffer is None or len(audio_buffer) == 0:
            a_res = SingleModalityResult(modality="Audio", status="Unavailable")
        else:
            try:
                mel_spec = self.a_proc.compute_log_mel_spectrogram(audio_buffer).to(self.device).unsqueeze(0)
                with torch.no_grad():
                    logits, a_emb = a_model(mel_spec)
                    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                    pred_idx = int(probs.argmax())
                    a_res = SingleModalityResult(
                        modality="Audio",
                        status="Analyzed",
                        prediction_label=INT_TO_LABEL[pred_idx],
                        confidence_pct=float(probs[pred_idx] * 100.0),
                        scam_risk_prob=float(probs[2] + probs[3]),
                        indicators=["Acoustic spectral patterns analyzed by trained audio CNN."],
                    )
            except Exception as e:
                a_res = SingleModalityResult(modality="Audio", status=f"Error: {e}")

        # 3. Transcript Model Inference
        t_model = self._load_model("transcript")
        t_emb: Optional[torch.Tensor] = None
        text_indicators: List[str] = []
        if transcript_text and transcript_text.strip():
            text_indicators = self.t_proc.extract_indicators(transcript_text)

        if t_model is None:
            t_res = SingleModalityResult(modality="Transcript", status="Model Not Trained", indicators=text_indicators)
        elif not transcript_text or not transcript_text.strip():
            t_res = SingleModalityResult(modality="Transcript", status="Unavailable")
        else:
            try:
                token_tensor = self.t_proc.tokenize_to_tensor(transcript_text).to(self.device).unsqueeze(0)
                with torch.no_grad():
                    logits, t_emb = t_model(token_tensor)
                    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                    pred_idx = int(probs.argmax())
                    t_res = SingleModalityResult(
                        modality="Transcript",
                        status="Analyzed",
                        prediction_label=INT_TO_LABEL[pred_idx],
                        confidence_pct=float(probs[pred_idx] * 100.0),
                        scam_risk_prob=float(probs[2] + probs[3]),
                        indicators=text_indicators,
                    )
            except Exception as e:
                t_res = SingleModalityResult(modality="Transcript", status=f"Error: {e}", indicators=text_indicators)

        # 4. Multimodal Fusion Model
        f_model = self._load_model("fusion")
        if f_model is None:
            f_status = "Model Not Trained"
            final_pred = "Unavailable"
            final_conf = None
            final_prob = None
            final_risk = RiskCategory.INCONCLUSIVE
        elif v_emb is None and a_emb is None and t_emb is None:
            f_status = "Unavailable"
            final_pred = "Inconclusive"
            final_conf = None
            final_prob = None
            final_risk = RiskCategory.INCONCLUSIVE
        else:
            try:
                risk_cat, scam_prob, conf, _ = f_model.predict_single(v_emb, a_emb, t_emb, self.device)
                # Consensus guard: if every analyzed modality predicts Low with low scam prob, do not escalate
                analyzed_mods = [r for r in (v_res, a_res, t_res) if r.status == "Analyzed"]
                if analyzed_mods and all(
                    r.prediction_label == "Low" and (r.scam_risk_prob or 0.0) < 0.35
                    for r in analyzed_mods
                ):
                    risk_cat = RiskCategory.LOW
                    conf = max(conf, float(np.mean([r.confidence_pct or 0.0 for r in analyzed_mods])))
                f_status = "Analyzed"
                final_pred = risk_cat.value
                final_conf = conf
                final_prob = scam_prob
                final_risk = risk_cat
            except Exception as e:
                f_status = f"Error: {e}"
                final_pred = "Error"
                final_conf = None
                final_prob = None
                final_risk = RiskCategory.INCONCLUSIVE

        end_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        proc_ms = (time.time() - t0) * 1000.0

        # Combine all detected indicators
        combined_evidence = []
        if text_indicators:
            combined_evidence.extend(text_indicators)
        if v_res.status == "Analyzed" and v_res.indicators:
            combined_evidence.extend(v_res.indicators)
        if a_res.status == "Analyzed" and a_res.indicators:
            combined_evidence.extend(a_res.indicators)

        # 5. Vocal & Video Emotion Classification (when trained Emotion models are available)
        detected_emotion = "Unavailable"
        emotion_conf: Optional[float] = None
        emo_model = self._load_model("emotion_audio")
        if emo_model is not None and audio_buffer is not None and len(audio_buffer) > 0:
            try:
                mel_spec = self.a_proc.compute_log_mel_spectrogram(audio_buffer).to(self.device).unsqueeze(0)
                with torch.no_grad():
                    emo_logits, _ = emo_model(mel_spec)
                    emo_probs = F.softmax(emo_logits, dim=-1).squeeze(0).cpu().numpy()
                    emo_idx = int(emo_probs.argmax())
                    detected_emotion = INT_TO_EMOTION.get(emo_idx, "Unknown")
                    emotion_conf = float(emo_probs[emo_idx] * 100.0)
                    combined_evidence.append(f"Detected Vocal Emotion: {detected_emotion} ({emotion_conf:.1f}%)")
            except Exception as e:
                logger.warning(f"Audio emotion classification error: {e}")

        detected_video_emotion = "Unavailable"
        video_emotion_conf: Optional[float] = None
        v_emo_model = self._load_model("emotion_video")
        if v_emo_model is not None and video_frames is not None and len(video_frames) > 0:
            try:
                processed = [self.v_proc.preprocess_frame(f) for f in video_frames[:self.v_proc.num_frames]]
                while len(processed) < self.v_proc.num_frames:
                    processed.append(processed[-1])
                t_frames = np.stack(processed, axis=0)
                t_frames = np.transpose(t_frames, (0, 3, 1, 2))
                v_tensor = torch.tensor(t_frames, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    v_emo_logits, _ = v_emo_model(v_tensor)
                    v_emo_probs = F.softmax(v_emo_logits, dim=-1).squeeze(0).cpu().numpy()
                    v_emo_idx = int(v_emo_probs.argmax())
                    detected_video_emotion = INT_TO_EMOTION.get(v_emo_idx, "Unknown")
                    video_emotion_conf = float(v_emo_probs[v_emo_idx] * 100.0)
                    combined_evidence.append(f"Detected Video Emotion: {detected_video_emotion} ({video_emotion_conf:.1f}%)")
            except Exception as e:
                logger.warning(f"Video emotion classification error: {e}")

        # Recommended safety actions
        if final_risk == RiskCategory.CRITICAL:
            recs = [
                "CRITICAL WARNING: DO NOT transfer any money or liquidate financial assets.",
                "DO NOT disclose OTPs, passwords, UPI PINs, or banking details to anyone on video.",
                "DO NOT install remote-access software (AnyDesk, TeamViewer, QuickSupport) or share your screen.",
                "Hang up the call immediately. Legitimate law enforcement never conducts trials or arrests over video calls.",
                "Verify independently by calling the official cybercrime helpline (1930 in India) or visiting your local police station.",
            ]
        elif final_risk == RiskCategory.HIGH:
            recs = [
                "POSSIBLE DIGITAL ARREST SCAM DETECTED.",
                "Pause the interaction immediately and DO NOT make any payments or security deposits.",
                "Law enforcement agencies do NOT issue arrest warrants or demand money via video calls.",
                "Consult a trusted family member or contact official emergency services directly.",
            ]
        elif final_risk == RiskCategory.MODERATE:
            recs = [
                "Exercise caution: verify the caller's identity through independent, official channels.",
                "Never reveal sensitive personal or financial information on an unsolicited video call.",
            ]
        else:
            recs = ["Standard vigilance advised during video calls."]

        # Check alert triggering (with 2-hit hysteresis for live video calls to curb false positives)
        evidence_str = "; ".join(combined_evidence)
        if source == "Live video call":
            if final_risk.is_actionable:
                self._live_actionable_streak += 1
            else:
                self._live_actionable_streak = 0
            if self._live_actionable_streak >= 2:
                should_alert, is_esc = self.rate_limiter.should_trigger_alert(final_risk, evidence_str)
            else:
                should_alert, is_esc = False, False
        else:
            should_alert, is_esc = self.rate_limiter.should_trigger_alert(final_risk, evidence_str)

        versions = {
            "video": "v1.0" if v_model else "Not Trained",
            "audio": "v1.0" if a_model else "Not Trained",
            "transcript": "v1.0" if t_model else "Not Trained",
            "fusion": "v1.0" if f_model else "Not Trained",
        }

        return ComprehensiveAnalysisResult(
            source=source,
            start_time=start_ts,
            end_time=end_ts,
            processing_duration_ms=proc_ms,
            recording_duration_sec=recording_duration_sec,
            video_result=v_res,
            audio_result=a_res,
            transcript_result=t_res,
            fusion_status=f_status,
            final_prediction=final_pred,
            final_confidence_pct=final_conf,
            final_scam_prob=final_prob,
            final_risk_category=final_risk,
            combined_evidence=combined_evidence,
            recommended_actions=recs,
            model_versions=versions,
            should_alert=should_alert,
            is_critical_escalation=is_esc,
            detected_emotion=detected_emotion,
            emotion_confidence_pct=emotion_conf,
            detected_video_emotion=detected_video_emotion,
            video_emotion_confidence_pct=video_emotion_conf,
            transcribed_text=transcribed_text,
        )
