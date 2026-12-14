"""PyTorch Datasets and DataLoaders for video, audio, transcript, and multimodal training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.validators import LABEL_TO_INT
from src.preprocessing.audio_processor import AudioProcessor
from src.preprocessing.text_processor import TextProcessor
from src.preprocessing.video_processor import VideoProcessor


class VideoDataset(Dataset):
    """PyTorch Dataset loading video samples and outputting (num_frames, 3, 224, 224) tensors."""

    def __init__(self, samples: List[Dict[str, Any]], base_dir: Path, processor: Optional[VideoProcessor] = None):
        self.samples = samples
        self.base_dir = base_dir
        self.processor = processor or VideoProcessor()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.samples[idx]
        file_path = self.base_dir / item["video_file"]
        video_tensor = self.processor.extract_frames_from_file(file_path)
        label_int = LABEL_TO_INT.get(item["label"], 0)
        return video_tensor, torch.tensor(label_int, dtype=torch.long)


class AudioDataset(Dataset):
    """PyTorch Dataset loading audio samples and outputting (1, n_mels, time_frames) Log-Mel tensors."""

    def __init__(self, samples: List[Dict[str, Any]], base_dir: Path, processor: Optional[AudioProcessor] = None):
        self.samples = samples
        self.base_dir = base_dir
        self.processor = processor or AudioProcessor()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.samples[idx]
        file_path = self.base_dir / item["audio_file"]
        raw_audio = self.processor.extract_audio_from_file(file_path)
        mel_tensor = self.processor.compute_log_mel_spectrogram(raw_audio)
        label_int = LABEL_TO_INT.get(item["label"], 0)
        return mel_tensor, torch.tensor(label_int, dtype=torch.long)


class TranscriptDataset(Dataset):
    """PyTorch Dataset loading text samples and outputting token tensors."""

    def __init__(self, samples: List[Dict[str, Any]], base_dir: Path, processor: Optional[TextProcessor] = None):
        self.samples = samples
        self.base_dir = base_dir
        self.processor = processor or TextProcessor()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.samples[idx]
        text = item.get("text")
        if not text and item.get("text_file"):
            p = self.base_dir / item["text_file"]
            if p.exists():
                text = p.read_text(encoding="utf-8")
        tokens = self.processor.tokenize_to_tensor(text or "")
        label_int = LABEL_TO_INT.get(item["label"], 0)
        return tokens, torch.tensor(label_int, dtype=torch.long)


class MultimodalDataset(Dataset):
    """PyTorch Dataset loading aligned multimodal samples with missing-modality masks."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        base_dir: Path,
        v_proc: Optional[VideoProcessor] = None,
        a_proc: Optional[AudioProcessor] = None,
        t_proc: Optional[TextProcessor] = None,
    ):
        self.samples = samples
        self.base_dir = base_dir
        self.v_proc = v_proc or VideoProcessor()
        self.a_proc = a_proc or AudioProcessor()
        self.t_proc = t_proc or TextProcessor()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.samples[idx]

        # 1. Video
        v_file = item.get("video_file")
        has_v = False
        if v_file and (self.base_dir / v_file).exists():
            v_tensor = self.v_proc.extract_frames_from_file(self.base_dir / v_file)
            has_v = True
        else:
            v_tensor = torch.zeros((self.v_proc.num_frames, 3, self.v_proc.target_size, self.v_proc.target_size))

        # 2. Audio
        a_file = item.get("audio_file")
        has_a = False
        if a_file and (self.base_dir / a_file).exists():
            raw_a = self.a_proc.extract_audio_from_file(self.base_dir / a_file)
            a_tensor = self.a_proc.compute_log_mel_spectrogram(raw_a)
            has_a = True
        elif v_file and (self.base_dir / v_file).exists():
            # Attempt demuxing audio from the video container
            raw_a = self.a_proc.extract_audio_from_file(self.base_dir / v_file)
            if len(raw_a) > 0:
                a_tensor = self.a_proc.compute_log_mel_spectrogram(raw_a)
                has_a = True
            else:
                a_tensor = torch.zeros((1, self.a_proc.n_mels, 156))
        else:
            a_tensor = torch.zeros((1, self.a_proc.n_mels, 156))

        # 3. Transcript
        text = item.get("text")
        has_t = False
        if not text and item.get("text_file"):
            p = self.base_dir / item["text_file"]
            if p.exists():
                text = p.read_text(encoding="utf-8")
        if text and text.strip():
            t_tensor = self.t_proc.tokenize_to_tensor(text)
            has_t = True
        else:
            t_tensor = torch.zeros(self.t_proc.max_length, dtype=torch.long)

        # Modality mask: [has_video, has_audio, has_transcript]
        mask = torch.tensor([1.0 if has_v else 0.0, 1.0 if has_a else 0.0, 1.0 if has_t else 0.0], dtype=torch.float32)
        label_int = LABEL_TO_INT.get(item["label"], 0)

        return v_tensor, a_tensor, t_tensor, mask, torch.tensor(label_int, dtype=torch.long)
