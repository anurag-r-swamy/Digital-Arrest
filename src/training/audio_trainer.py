"""Audio Model training pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import torch
from torch.utils.data import DataLoader

from src.config import AudioModelConfig, app_config
from src.data.loaders import AudioDataset
from src.data.splitters import split_dataset_grouped
from src.data.validators import DatasetValidator
from src.preprocessing.audio_processor import AudioProcessor
from src.training.audio_model import AudioScamClassifier
from src.training.trainer_base import TrainerBase

logger = logging.getLogger("training.audio")


def train_audio_model(
    manifest_path: Optional[Path] = None,
    config: Optional[AudioModelConfig] = None,
    output_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int, float, float, str], None]] = None,
) -> Dict[str, Any]:
    manifest = manifest_path or (app_config.datasets_dir / "audio" / "manifest.json")
    cfg = config or app_config.audio
    out_dir = Path(output_dir or (app_config.models_dir / "audio"))
    out_dir.mkdir(parents=True, exist_ok=True)

    val_res = DatasetValidator.validate_manifest_file(manifest, "audio")
    if not val_res.is_valid:
        raise ValueError(f"Audio dataset validation failed: {val_res.errors}")

    with open(manifest, "r", encoding="utf-8") as f:
        samples = json.load(f)["samples"]

    train_s, val_s, test_s = split_dataset_grouped(samples, seed=42)
    processor = AudioProcessor(
        target_sr=cfg.sample_rate,
        n_mels=cfg.n_mels,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        duration_sec=cfg.duration_sec,
    )

    train_ds = AudioDataset(train_s, base_dir=manifest.parent, processor=processor)
    val_ds = AudioDataset(val_s, base_dir=manifest.parent, processor=processor)
    test_ds = AudioDataset(test_s, base_dir=manifest.parent, processor=processor)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    model = AudioScamClassifier(cfg)
    trainer = TrainerBase(model, output_dir=out_dir, progress_callback=progress_callback)

    train_res = trainer.train_loop(train_loader, val_loader, epochs=cfg.epochs, lr=cfg.learning_rate)
    eval_report = trainer.evaluate_test_loader(test_loader, model_name="AudioScamClassifier")

    # Save metadata
    meta = {
        "model_type": "audio",
        "version": "1.0",
        "config": asdict(cfg),
        "total_samples": len(samples),
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "test_samples": len(test_s),
        "test_accuracy": eval_report.accuracy,
        "test_macro_f1": eval_report.macro_f1,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {"training": train_res, "evaluation": asdict(eval_report)}
