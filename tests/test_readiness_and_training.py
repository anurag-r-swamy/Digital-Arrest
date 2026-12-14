"""Integration tests for model training pipelines, readiness checks, and checkpoint validation."""

import json
from pathlib import Path
import pytest
import torch

from src.config import TranscriptModelConfig, app_config
from src.inference.readiness import ModelReadinessManager
from src.training.transcript_trainer import train_transcript_model


def test_model_readiness_detects_untrained_state(tmp_path: Path):
    rep = ModelReadinessManager.check_model_status("transcript")
    # If no model weights exist, it must be marked as not ready
    if not (app_config.models_dir / "transcript" / "model.pt").exists():
        assert rep.is_ready is False
        assert rep.status == "TRAINING_REQUIRED"


def test_transcript_model_real_training_workflow(tmp_path: Path):
    # Create a real, minimal labeled dataset
    dataset_dir = tmp_path / "transcripts"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = dataset_dir / "manifest.json"

    samples = [
        {"id": "t1", "session_id": "s1", "label": "Critical", "text": "This is CBI police. You are placed under digital arrest. Transfer funds now."},
        {"id": "t2", "session_id": "s2", "label": "High", "text": "Arrest warrant registered against your identity for an illegal drug parcel."},
        {"id": "t3", "session_id": "s3", "label": "Moderate", "text": "We are calling from police inquiry cell. Do not inform your family."},
        {"id": "t4", "session_id": "s4", "label": "Low", "text": "Hello team, let us review the monthly sprint goals and performance."},
        {"id": "t5", "session_id": "s5", "label": "Critical", "text": "Share your OTP and UPI PIN immediately to avoid jail."},
        {"id": "t6", "session_id": "s6", "label": "Low", "text": "The project documentation has been updated on the main branch."},
    ]
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump({"samples": samples}, f)

    out_models_dir = tmp_path / "models_out"
    cfg = TranscriptModelConfig(vocab_size=200, max_length=32, d_model=64, n_heads=2, num_layers=1, epochs=2, batch_size=2)

    # Train the actual model
    train_res = train_transcript_model(manifest_path=manifest_p, config=cfg, output_dir=out_models_dir)

    assert "training" in train_res
    assert "evaluation" in train_res
    assert (out_models_dir / "model.pt").exists()
    assert (out_models_dir / "metadata.json").exists()
    assert (out_models_dir / "vocab.json").exists()

    # Load and test the state_dict
    ckpt = torch.load(out_models_dir / "model.pt", map_location="cpu")
    assert "model_state_dict" in ckpt
    assert ckpt["epoch"] == 2
