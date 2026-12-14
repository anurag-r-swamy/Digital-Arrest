"""Indian Vocal Emotion Recognition Model training pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import torch
from torch.utils.data import DataLoader

from src.config import AudioModelConfig, EMOTION_TO_INT, VideoModelConfig, app_config
from src.data.loaders import AudioDataset, VideoDataset
from src.data.splitters import split_dataset_grouped
from src.preprocessing.audio_processor import AudioProcessor
from src.preprocessing.video_processor import VideoProcessor
from src.training.audio_model import AudioScamClassifier
from src.training.trainer_base import TrainerBase
from src.training.video_model import VideoScamClassifier

logger = logging.getLogger("training.emotion_audio")


def train_emotion_audio_model(
    manifest_path: Optional[Path] = None,
    config: Optional[AudioModelConfig] = None,
    output_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int, float, float, str], None]] = None,
) -> Dict[str, Any]:
    manifest = manifest_path or (app_config.datasets_dir / "emotion_audio" / "manifest.json")
    cfg = config or app_config.audio
    out_dir = Path(output_dir or (app_config.models_dir / "emotion_audio"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest.exists():
        raise FileNotFoundError(f"Emotion audio manifest not found: {manifest}")

    with open(manifest, "r", encoding="utf-8") as f:
        raw_samples = json.load(f)["samples"]

    # Map emotion labels to canonical 4-class integer indices for AudioDataset
    samples = []
    for s in raw_samples:
        emo = s.get("emotion", "Calm / Neutral")
        if emo not in EMOTION_TO_INT:
            continue
        item = dict(s)
        # Map via VALID_LABELS index parity so AudioDataset loads cleanly
        idx = EMOTION_TO_INT[emo]
        item["label"] = ["Low", "Moderate", "High", "Critical"][idx]
        samples.append(item)

    if len(samples) < 8:
        raise ValueError(f"Not enough emotion samples ({len(samples)}) to train.")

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
    trainer = TrainerBase(model=model, output_dir=out_dir, progress_callback=progress_callback)
    history = trainer.train_loop(train_loader, val_loader, epochs=cfg.epochs, lr=cfg.learning_rate)

    eval_report = trainer.evaluate_test_loader(test_loader, model_name="IndianAudioEmotionClassifier")

    meta = {
        "model_type": "emotion_audio",
        "version": "1.0",
        "config": asdict(cfg),
        "emotion_labels": list(EMOTION_TO_INT.keys()),
        "total_samples": len(samples),
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "test_samples": len(test_s),
        "test_accuracy": eval_report.accuracy,
        "test_macro_f1": eval_report.macro_f1,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {"history": history, "evaluation": asdict(eval_report)}


def train_emotion_video_model(
    manifest_path: Optional[Path] = None,
    config: Optional[VideoModelConfig] = None,
    output_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int, float, float, str], None]] = None,
) -> Dict[str, Any]:
    manifest = manifest_path or (app_config.datasets_dir / "emotion_video" / "manifest.json")
    cfg = config or app_config.video
    out_dir = Path(output_dir or (app_config.models_dir / "emotion_video"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest.exists():
        raise FileNotFoundError(f"Emotion video manifest not found: {manifest}")

    with open(manifest, "r", encoding="utf-8") as f:
        raw_samples = json.load(f)["samples"]

    samples = []
    for s in raw_samples:
        emo = s.get("emotion", "Calm / Neutral")
        if emo not in EMOTION_TO_INT:
            continue
        item = dict(s)
        idx = EMOTION_TO_INT[emo]
        item["label"] = ["Low", "Moderate", "High", "Critical"][idx]
        samples.append(item)

    if len(samples) < 6:
        raise ValueError(f"Not enough video emotion samples ({len(samples)}) to train.")

    train_s, val_s, test_s = split_dataset_grouped(samples, seed=42)
    processor = VideoProcessor(target_size=cfg.input_size, target_fps=cfg.fps, num_frames=cfg.num_frames)

    train_ds = VideoDataset(train_s, base_dir=manifest.parent, processor=processor)
    val_ds = VideoDataset(val_s, base_dir=manifest.parent, processor=processor)
    test_ds = VideoDataset(test_s, base_dir=manifest.parent, processor=processor)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    model = VideoScamClassifier(cfg)
    trainer = TrainerBase(model=model, output_dir=out_dir, progress_callback=progress_callback)
    history = trainer.train_loop(train_loader, val_loader, epochs=cfg.epochs, lr=cfg.learning_rate)

    eval_report = trainer.evaluate_test_loader(test_loader, model_name="VideoEmotionClassifier")

    meta = {
        "model_type": "emotion_video",
        "version": "1.0",
        "config": asdict(cfg),
        "emotion_labels": list(EMOTION_TO_INT.keys()),
        "total_samples": len(samples),
        "train_samples": len(train_s),
        "val_samples": len(val_s),
        "test_samples": len(test_s),
        "test_accuracy": eval_report.accuracy,
        "test_macro_f1": eval_report.macro_f1,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {"history": history, "evaluation": asdict(eval_report)}
