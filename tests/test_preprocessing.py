"""Unit tests for video, audio, and text preprocessing pipelines."""

import numpy as np
import pytest
import torch

from src.preprocessing.audio_processor import AudioProcessor
from src.preprocessing.text_processor import TextProcessor
from src.preprocessing.video_processor import VideoProcessor


def test_video_processor_frame_preprocessing():
    vp = VideoProcessor(target_size=224, target_fps=5, num_frames=8)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    processed = vp.preprocess_frame(dummy_frame)
    assert processed.shape == (224, 224, 3)
    assert processed.dtype == np.float32


def test_audio_processor_log_mel():
    ap = AudioProcessor(target_sr=16000, n_mels=64, duration_sec=2.0)
    # 2 seconds of 440 Hz tone
    t = np.linspace(0, 2.0, 32000, endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    mel = ap.compute_log_mel_spectrogram(audio)
    assert mel.ndim == 3
    assert mel.shape[0] == 1  # 1 channel
    assert mel.shape[1] == 64  # 64 mel bands
    assert mel.shape[2] > 0


def test_text_processor_indicators_and_tokenization():
    tp = TextProcessor(vocab_size=1000, max_length=64)
    text = "I am a CBI police officer calling to issue a digital arrest warrant and freeze your bank account."
    indicators = tp.extract_indicators(text)
    assert len(indicators) >= 2
    assert any("LAW_ENFORCEMENT_IMPERSONATION" in ind for ind in indicators)
    assert any("DIGITAL_ARREST_CLAIM" in ind or "LEGAL_THREAT" in ind for ind in indicators)

    tensor = tp.tokenize_to_tensor(text)
    assert tensor.shape == (64,)
    assert tensor.dtype == torch.long
