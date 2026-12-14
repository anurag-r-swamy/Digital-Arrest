"""Offline Speech-to-Text (ASR) transcriber using Faster-Whisper for live and uploaded audio."""

from __future__ import annotations

import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("preprocessing.speech_transcriber")


class SpeechTranscriber:
    """Lazy-loading Faster-Whisper CPU/GPU transcriber for 16kHz mono audio buffers."""

    def __init__(self, model_size: str = "tiny"):
        self.model_size = model_size
        self._model = None
        self._load_failed = False

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        if self._load_failed:
            return False
        try:
            import torch
            from faster_whisper import WhisperModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            self._model = WhisperModel(self.model_size, device=device, compute_type=compute_type)
            logger.info(f"Loaded Faster-Whisper '{self.model_size}' on {device} ({compute_type}).")
            return True
        except Exception as e:
            logger.warning(f"Faster-Whisper unavailable for auto-transcription: {e}")
            self._load_failed = True
            return False

    def transcribe(self, audio_buffer: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        """Transcribes a 16kHz mono audio buffer into text, returning None if silent or unavailable."""
        if audio_buffer is None or len(audio_buffer) < sample_rate // 2:
            return None

        audio = np.asarray(audio_buffer, dtype=np.float32).reshape(-1)
        if np.max(np.abs(audio)) < 1e-4:
            return None
        if np.max(np.abs(audio)) > 1.0:
            audio = audio / 32768.0

        if not self._ensure_model():
            return None

        try:
            segments, _ = self._model.transcribe(audio, beam_size=1, vad_filter=True)
            text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
            return text if text else None
        except Exception as e:
            logger.warning(f"Audio transcription failed: {e}")
            return None
