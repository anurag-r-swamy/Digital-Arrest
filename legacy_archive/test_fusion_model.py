"""Unit tests for the PyTorch multimodal fusion architecture and checkpoints."""

from pathlib import Path
import numpy as np
import pytest
import torch

from vidarrestnet.config import FusionConfig, RiskLevel
from vidarrestnet.models.checkpoint import CheckpointManager
from vidarrestnet.models.fusion import FusionModelManager, MultimodalFusionNet


def test_fusion_model_forward_shapes():
    config = FusionConfig()
    model = MultimodalFusionNet(config)

    batch_size = 4
    v = torch.randn(batch_size, config.video_dim)
    a = torch.randn(batch_size, config.audio_dim)
    s = torch.randn(batch_size, config.semantic_dim)
    m = torch.randn(batch_size, config.metadata_dim)

    logits = model(v, a, s, m)
    assert logits.shape == (batch_size, config.num_classes)


def test_untrained_fusion_manager_status():
    manager = FusionModelManager()
    assert manager.is_weights_loaded is False

    # Inference on untrained manager must disclose untrained status
    out = manager.predict(
        visual_emb=np.zeros(256, dtype=np.float32),
        acoustic_emb=np.zeros(128, dtype=np.float32),
        semantic_emb=np.zeros(64, dtype=np.float32),
        metadata_emb=np.zeros(32, dtype=np.float32),
    )
    assert out.is_trained is False
    assert out.risk_level == RiskLevel.INCONCLUSIVE
    assert "No trained multimodal weights" in out.notes


def test_checkpoint_save_and_load(tmp_path: Path):
    config = FusionConfig()
    model1 = MultimodalFusionNet(config)
    save_path = tmp_path / "test_checkpoint.pt"

    saved = CheckpointManager.save_checkpoint(
        model=model1,
        save_path=save_path,
        epoch=1,
        metrics={"accuracy": 0.95},
        config=config,
    )
    assert saved is True
    assert save_path.exists()

    model2 = MultimodalFusionNet(config)
    loaded, payload = CheckpointManager.load_checkpoint(save_path, model2)
    assert loaded is True
    assert payload["epoch"] == 1
    assert payload["metrics"]["accuracy"] == 0.95


def test_corrupt_checkpoint_handling(tmp_path: Path):
    corrupt_file = tmp_path / "corrupt.pt"
    corrupt_file.write_bytes(b"not a valid torch checkpoint")

    config = FusionConfig()
    model = MultimodalFusionNet(config)
    loaded, payload = CheckpointManager.load_checkpoint(corrupt_file, model)
    assert loaded is False
    assert "error" in payload
