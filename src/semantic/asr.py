"""Offline faster-whisper wrapper with language auto-detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WordTimestamp:
    """Word-level timing for downstream semantic and explanation logic."""

    word: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True)
class TranscriptResult:
    """Structured ASR output with full text and per-word metadata."""

    text: str
    language: str
    language_probability: float
    words: list[WordTimestamp]


class OfflineASR:
    """faster-whisper wrapper using local assets only."""

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        compute_type: str = "auto",
        cpu_threads: int = 4,
        num_workers: int = 1,
    ) -> None:
        if not model_path:
            raise ValueError("A local ASR model path is required for offline inference.")
        self.model_path = model_path
        self.device = _resolve_device(device)
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.num_workers = num_workers
        self._model: Any | None = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("faster-whisper is required for ASR.") from exc

        local_path = Path(self.model_path)
        if not local_path.exists():
            raise FileNotFoundError(f"ASR model path does not exist: {local_path}")
        self._model = WhisperModel(
            model_size_or_path=str(local_path),
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
            num_workers=self.num_workers,
            local_files_only=True,
        )
        return self._model

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        language: str | None = None,
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> TranscriptResult:
        """Transcribe one local chunk with auto language detection and word times."""
        model = self._ensure_model()
        mono = np.asarray(audio, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return TranscriptResult("", "unknown", 0.0, [])

        # faster-whisper accepts float32 PCM as ndarray at 16kHz.
        if sample_rate != 16000:
            mono = _resample_linear(mono, sample_rate, 16000)

        segments, info = model.transcribe(
            mono,
            beam_size=beam_size,
            language=language,
            vad_filter=vad_filter,
            word_timestamps=True,
        )

        words: list[WordTimestamp] = []
        parts: list[str] = []
        for segment in segments:
            text = (segment.text or "").strip()
            if text:
                parts.append(text)
            for word in segment.words or []:
                words.append(
                    WordTimestamp(
                        word=(word.word or "").strip(),
                        start=float(word.start or 0.0),
                        end=float(word.end or 0.0),
                        probability=float(word.probability or 0.0),
                    )
                )
        return TranscriptResult(
            text=" ".join(parts).strip(),
            language=str(getattr(info, "language", "unknown")),
            language_probability=float(getattr(info, "language_probability", 0.0)),
            words=words,
        )


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample using linear interpolation to avoid extra runtime dependencies."""
    if source_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    duration = audio.size / float(source_rate)
    target_len = int(round(duration * target_rate))
    if target_len <= 1:
        return np.zeros(1, dtype=np.float32)
    source_positions = np.linspace(0.0, audio.size - 1, num=audio.size, dtype=np.float32)
    target_positions = np.linspace(0.0, audio.size - 1, num=target_len, dtype=np.float32)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)
