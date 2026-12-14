"""Video Model training pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import torch
from torch.utils.data import DataLoader

from src.config import VideoModelConfig, app_config
from src.data.loaders import VideoDataset
from src.data.splitters import split_dataset_grouped
from src.data.validators import DatasetValidator
from src.preprocessing.video_processor import VideoProcessor
from src.training.trainer_base import TrainerBase
from src.training.video_model import VideoScamClassifier

logger = logging.getLogger("training.video")


def train_video_model(
    manifest_path: Optional[Path] = None,
    config: Optional[VideoModelConfig] = None,
    output_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int, float, float, str], None]] = None,
) -> Dict[str, Any]:
    manifest = manifest_path or (app_config.datasets_dir / "video" / "manifest.json")
    cfg = config or app_config.video
    out_dir = Path(output_dir or (app_config.models_dir / "video"))
    out_dir.mkdir(parents=True, exist_ok=True)

    val_res = DatasetValidator.validate_manifest_file(manifest, "video")
    if not val_res.is_valid:
        raise ValueError(f"Video dataset validation failed: {val_res.errors}")

    with open(manifest, "r", encoding="utf-8") as f:
        samples = json.load(f)["samples"]

    train_s, val_s, test_s = split_dataset_grouped(samples, seed=42)
    processor = VideoProcessor(target_size=cfg.input_size, target_fps=cfg.fps, num_frames=cfg.num_frames)

    train_ds = VideoDataset(train_s, base_dir=manifest.parent, processor=processor)
    val_ds = VideoDataset(val_s, base_dir=manifest.parent, processor=processor)
    test_ds = VideoDataset(test_s, base_dir=manifest.parent, processor=processor)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    model = VideoScamClassifier(cfg)
    trainer = TrainerBase(model, output_dir=out_dir, progress_callback=progress_callback)

    train_res = trainer.train_loop(train_loader, val_loader, epochs=cfg.epochs, lr=cfg.learning_rate)
    eval_report = trainer.evaluate_test_loader(test_loader, model_name="VideoScamClassifier")

    # Save metadata
    meta = {
        "model_type": "video",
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
