"""Application configuration, thresholds, and operational parameters."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional


class RiskLevel(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    INCONCLUSIVE = "INCONCLUSIVE"
    ERROR = "ERROR"

    @property
    def display_name(self) -> str:
        return self.value

    @property
    def is_actionable(self) -> bool:
        return self in (RiskLevel.HIGH, RiskLevel.CRITICAL)


class ModalityType(str, Enum):
    VIDEO = "video"
    AUDIO = "audio"
    TRANSCRIPT = "transcript"
    METADATA = "metadata"


class CaptureSourceType(str, Enum):
    NONE = "none"
    SCREEN_WINDOW = "screen_window"
    MICROPHONE = "microphone"
    SYSTEM_AUDIO_LOOPBACK = "system_audio_loopback"
    FILE_INPUT = "file_input"
    TRANSCRIPT_MANUAL = "transcript_manual"
    DEMO_STREAM = "demo_stream"


@dataclass
class VideoConfig:
    target_fps: int = 5
    target_width: int = 224
    target_height: int = 224
    embedding_dim: int = 256
    cache_max_frames: int = 30
    enable_deepfake_detector: bool = False


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    n_mfcc: int = 40
    hop_length: int = 512
    n_fft: int = 2048
    embedding_dim: int = 128
    chunk_duration_sec: float = 3.0


@dataclass
class TranscriptConfig:
    embedding_dim: int = 64
    max_history_segments: int = 50
    normalize_text: bool = True
    context_window_sec: float = 30.0


@dataclass
class MetadataConfig:
    embedding_dim: int = 32


@dataclass
class FusionConfig:
    video_dim: int = 256
    audio_dim: int = 128
    semantic_dim: int = 64
    metadata_dim: int = 32
    total_dim: int = 480
    hidden_dim_1: int = 256
    hidden_dim_2: int = 128
    num_classes: int = 4
    dropout_1: float = 0.4
    dropout_2: float = 0.3


@dataclass
class ThresholdConfig:
    # Heuristic indicator score thresholds (0.0 to 1.0)
    low_upper: float = 0.25
    moderate_upper: float = 0.55
    high_upper: float = 0.75
    # If >= high_upper (0.75), risk level is CRITICAL
    # If >= moderate_upper (0.55) and < 0.75, HIGH
    # If >= low_upper (0.25) and < 0.55, MODERATE
    # Otherwise LOW

    # Minimum indicators required for CRITICAL escalation
    critical_min_indicators: int = 2


@dataclass
class NotificationConfig:
    enable_sound: bool = True
    rate_limit_cooldown_sec: float = 15.0
    overlay_always_on_top: bool = True


@dataclass
class StorageConfig:
    enable_event_logging: bool = False
    enable_raw_media_saving: bool = False
    db_path: Path = field(default_factory=lambda: Path("data") / "vidarrestnet.db")
    log_dir: Path = field(default_factory=lambda: Path("data") / "logs")
    max_history_records: int = 500


@dataclass
class AppConfig:
    app_name: str = "VidArrestNet"
    version: str = "1.0.0-prototype"
    data_dir: Path = field(default_factory=lambda: Path("data"))
    models_dir: Path = field(default_factory=lambda: Path("data") / "models")
    checkpoints_dir: Path = field(default_factory=lambda: Path("data") / "models" / "checkpoints")
    video: VideoConfig = field(default_factory=VideoConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    transcript: TranscriptConfig = field(default_factory=TranscriptConfig)
    metadata: MetadataConfig = field(default_factory=MetadataConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    notification: NotificationConfig = field(default_factory=NotificationConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.storage.log_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "datasets" / "raw").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "datasets" / "processed").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "datasets" / "labels").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "evaluation").mkdir(parents=True, exist_ok=True)


default_config = AppConfig()
