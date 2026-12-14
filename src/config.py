"""Application configuration, model architectures, directories, and thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional


class RiskCategory(str, Enum):
    LOW = "Low"
    MODERATE = "Moderate"
    HIGH = "High"
    CRITICAL = "Critical"
    INCONCLUSIVE = "Inconclusive"

    @property
    def is_actionable(self) -> bool:
        return self in (RiskCategory.HIGH, RiskCategory.CRITICAL)


class ModelType(str, Enum):
    VIDEO = "video"
    AUDIO = "audio"
    TRANSCRIPT = "transcript"
    FUSION = "fusion"
    EMOTION_AUDIO = "emotion_audio"
    EMOTION_VIDEO = "emotion_video"


EMOTION_LABELS = ["Calm / Neutral", "Distressed / Sad", "Urgent / Fearful", "Angry / Coercive"]
EMOTION_TO_INT = {lbl: i for i, lbl in enumerate(EMOTION_LABELS)}
INT_TO_EMOTION = {i: lbl for i, lbl in enumerate(EMOTION_LABELS)}


@dataclass
class VideoModelConfig:
    input_size: int = 224
    fps: int = 5
    num_frames: int = 16
    embedding_dim: int = 128
    num_classes: int = 4  # Low, Moderate, High, Critical
    batch_size: int = 8
    learning_rate: float = 1e-4
    epochs: int = 10


@dataclass
class AudioModelConfig:
    sample_rate: int = 16000
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 512
    duration_sec: float = 5.0
    embedding_dim: int = 128
    num_classes: int = 4
    batch_size: int = 16
    learning_rate: float = 1e-3
    epochs: int = 10


@dataclass
class TranscriptModelConfig:
    vocab_size: int = 5000
    max_length: int = 128
    d_model: int = 128
    n_heads: int = 4
    num_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.2
    embedding_dim: int = 128
    num_classes: int = 4
    batch_size: int = 16
    learning_rate: float = 5e-4
    epochs: int = 10


@dataclass
class FusionModelConfig:
    video_dim: int = 128
    audio_dim: int = 128
    transcript_dim: int = 128
    fusion_hidden: int = 128
    num_classes: int = 4
    dropout: float = 0.3
    batch_size: int = 16
    learning_rate: float = 1e-3
    epochs: int = 10


@dataclass
class AppConfig:
    app_name: str = "VidArrestNet"
    version: str = "2.0.0-production"
    root_dir: Path = field(default_factory=lambda: Path("."))
    datasets_dir: Path = field(default_factory=lambda: Path("datasets"))
    models_dir: Path = field(default_factory=lambda: Path("models"))
    logs_dir: Path = field(default_factory=lambda: Path("logs"))

    video: VideoModelConfig = field(default_factory=VideoModelConfig)
    audio: AudioModelConfig = field(default_factory=AudioModelConfig)
    transcript: TranscriptModelConfig = field(default_factory=TranscriptModelConfig)
    fusion: FusionModelConfig = field(default_factory=FusionModelConfig)

    # Risk thresholds
    critical_threshold: float = 0.75
    high_threshold: float = 0.55
    moderate_threshold: float = 0.25

    def ensure_directories(self) -> None:
        for m in ["video", "audio", "transcripts", "multimodal"]:
            (self.datasets_dir / m).mkdir(parents=True, exist_ok=True)
        for m in ["video", "audio", "transcript", "fusion"]:
            (self.models_dir / m).mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


app_config = AppConfig()
app_config.ensure_directories()
