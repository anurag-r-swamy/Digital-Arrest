"""Multimodal dataset loader for user-supplied research data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from vidarrestnet.config import FusionConfig, RiskLevel
from vidarrestnet.dataset.manifest import DatasetSample
from vidarrestnet.modalities.audio import AudioProcessor
from vidarrestnet.modalities.metadata import MetadataProcessor, SessionContext
from vidarrestnet.modalities.transcript import SemanticScamDetector, TextNormalizer
from vidarrestnet.modalities.video import VideoProcessor

logger = logging.getLogger("vidarrestnet.dataset.loaders")

LABEL_TO_INDEX = {
    RiskLevel.LOW.value: 0,
    RiskLevel.MODERATE.value: 1,
    RiskLevel.HIGH.value: 2,
    RiskLevel.CRITICAL.value: 3,
}


class MultimodalDataset(Dataset):
    """PyTorch Dataset loading multimodal samples and generating 480-dim feature vectors."""

    def __init__(
        self,
        samples: List[DatasetSample],
        base_dir: Optional[Path] = None,
        config: Optional[FusionConfig] = None,
    ):
        self.samples = samples
        self.base_dir = Path(base_dir) if base_dir else Path(".")
        self.config = config or FusionConfig()

        self.video_proc = VideoProcessor(embedding_dim=self.config.video_dim)
        self.audio_proc = AudioProcessor(embedding_dim=self.config.audio_dim)
        self.semantic_detector = SemanticScamDetector(embedding_dim=self.config.semantic_dim)
        self.metadata_proc = MetadataProcessor(embedding_dim=self.config.metadata_dim)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]

        # 1. Transcript / Semantic branch (64 dims)
        text = sample.transcript_text
        if not text and sample.transcript_file:
            tf = self.base_dir / sample.transcript_file
            if tf.exists():
                try:
                    text = tf.read_text(encoding="utf-8")
                except Exception as e:
                    logger.warning(f"Could not read transcript {tf}: {e}")

        s_emb = self.semantic_detector.extract_semantic_embedding(text or "")

        # 2. Visual branch (256 dims)
        v_emb = np.zeros(self.config.video_dim, dtype=np.float32)
        has_video = False
        if sample.video_file:
            vf = self.base_dir / sample.video_file
            if vf.exists():
                try:
                    cap = cv2.VideoCapture(str(vf))
                    ret, frame = cap.read()
                    cap.release()
                    if ret and frame is not None:
                        v_emb, has_video = self.video_proc.extract_visual_embedding(frame)
                except Exception as e:
                    logger.warning(f"Could not read video {vf}: {e}")

        # 3. Audio branch (128 dims)
        a_emb = np.zeros(self.config.audio_dim, dtype=np.float32)
        has_audio = False
        if sample.audio_file:
            af = self.base_dir / sample.audio_file
            if af.exists():
                try:
                    # Basic 16-bit PCM wav reader fallback
                    import wave
                    with wave.open(str(af), "rb") as wf:
                        n_frames = wf.getnframes()
                        frames = wf.readframes(n_frames)
                        sr = wf.getframerate()
                        audio_np = np.frombuffer(frames, dtype=np.int16)
                        a_emb, has_audio = self.audio_proc.extract_acoustic_embedding(audio_np, original_sr=sr)
                except Exception as e:
                    logger.warning(f"Could not read audio {af}: {e}")

        # 4. Metadata branch (32 dims)
        ctx = SessionContext(
            duration_seconds=float(sample.metadata.get("duration_sec", 60.0)),
            total_indicators_detected=int(sample.metadata.get("indicator_count", 0)),
            is_video_available=has_video,
            is_audio_available=has_audio,
            is_transcript_available=bool(text),
        )
        m_emb = self.metadata_proc.extract_metadata_embedding(ctx)

        # 5. Label index (0 to 3)
        label_idx = LABEL_TO_INDEX.get(sample.label.upper(), 0)

        return (
            torch.tensor(v_emb, dtype=torch.float32),
            torch.tensor(a_emb, dtype=torch.float32),
            torch.tensor(s_emb, dtype=torch.float32),
            torch.tensor(m_emb, dtype=torch.float32),
            torch.tensor(label_idx, dtype=torch.long),
        )
