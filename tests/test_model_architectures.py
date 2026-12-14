"""Unit tests for the four deep learning model architectures."""

import pytest
import torch

from src.config import AudioModelConfig, FusionModelConfig, RiskCategory, TranscriptModelConfig, VideoModelConfig
from src.fusion.fusion_model import MultimodalFusionClassifier
from src.training.audio_model import AudioScamClassifier
from src.training.transcript_model import TranscriptScamClassifier
from src.training.video_model import VideoScamClassifier


def test_video_model_shapes():
    cfg = VideoModelConfig(num_frames=4, embedding_dim=128, num_classes=4)
    model = VideoScamClassifier(cfg)
    model.eval()

    # (batch_size=2, num_frames=4, channels=3, H=224, W=224)
    x = torch.randn(2, 4, 3, 224, 224)
    with torch.no_grad():
        logits, emb = model(x)

    assert logits.shape == (2, 4)
    assert emb.shape == (2, 128)


def test_audio_model_shapes():
    cfg = AudioModelConfig(n_mels=64, embedding_dim=128, num_classes=4)
    model = AudioScamClassifier(cfg)
    model.eval()

    # (batch_size=2, channels=1, n_mels=64, time_frames=80)
    x = torch.randn(2, 1, 64, 80)
    with torch.no_grad():
        logits, emb = model(x)

    assert logits.shape == (2, 4)
    assert emb.shape == (2, 128)


def test_transcript_model_shapes():
    cfg = TranscriptModelConfig(vocab_size=500, max_length=64, d_model=128, embedding_dim=128, num_classes=4)
    model = TranscriptScamClassifier(cfg)
    model.eval()

    # (batch_size=2, seq_len=64)
    x = torch.randint(0, 500, (2, 64))
    with torch.no_grad():
        logits, emb = model(x)

    assert logits.shape == (2, 4)
    assert emb.shape == (2, 128)


def test_multimodal_fusion_shapes_and_mask():
    cfg = FusionModelConfig(video_dim=128, audio_dim=128, transcript_dim=128, num_classes=4)
    model = MultimodalFusionClassifier(cfg)
    model.eval()

    B = 3
    v = torch.randn(B, 128)
    a = torch.randn(B, 128)
    t = torch.randn(B, 128)
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

    with torch.no_grad():
        logits = model(v, a, t, mask)

    assert logits.shape == (B, 4)

    # Test single prediction
    risk, scam_prob, conf, class_probs = model.predict_single(v[0:1], a[0:1], t[0:1], torch.device("cpu"))
    assert isinstance(risk, RiskCategory)
    assert 0.0 <= scam_prob <= 1.0
    assert 0.0 <= conf <= 100.0
    assert len(class_probs) == 4
