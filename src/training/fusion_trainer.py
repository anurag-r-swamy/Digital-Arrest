"""Multimodal Fusion Model training pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import FusionModelConfig, app_config
from src.data.loaders import MultimodalDataset
from src.data.splitters import split_dataset_grouped
from src.data.validators import DatasetValidator
from src.fusion.fusion_model import MultimodalFusionClassifier
from src.preprocessing.audio_processor import AudioProcessor
from src.preprocessing.text_processor import TextProcessor
from src.preprocessing.video_processor import VideoProcessor
from src.training.audio_model import AudioScamClassifier
from src.training.evaluator import ModelEvaluator
from src.training.transcript_model import TranscriptScamClassifier
from src.training.video_model import VideoScamClassifier

logger = logging.getLogger("training.fusion")


def train_fusion_model(
    manifest_path: Optional[Path] = None,
    config: Optional[FusionModelConfig] = None,
    output_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int, float, float, str], None]] = None,
) -> Dict[str, Any]:
    manifest = manifest_path or (app_config.datasets_dir / "multimodal" / "manifest.json")
    cfg = config or app_config.fusion
    out_dir = Path(output_dir or (app_config.models_dir / "fusion"))
    out_dir.mkdir(parents=True, exist_ok=True)

    val_res = DatasetValidator.validate_manifest_file(manifest, "multimodal")
    if not val_res.is_valid:
        raise ValueError(f"Multimodal dataset validation failed: {val_res.errors}")

    with open(manifest, "r", encoding="utf-8") as f:
        samples = json.load(f)["samples"]

    train_s, val_s, test_s = split_dataset_grouped(samples, seed=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load trained single-modality feature extractors if available; otherwise use initialized architectures
    v_model = VideoScamClassifier(app_config.video).to(device)
    v_weights = app_config.models_dir / "video" / "model.pt"
    if v_weights.exists():
        v_model.load_state_dict(torch.load(v_weights, map_location=device)["model_state_dict"])
    v_model.eval()

    a_model = AudioScamClassifier(app_config.audio).to(device)
    a_weights = app_config.models_dir / "audio" / "model.pt"
    if a_weights.exists():
        a_model.load_state_dict(torch.load(a_weights, map_location=device)["model_state_dict"])
    a_model.eval()

    t_model = TranscriptScamClassifier(app_config.transcript).to(device)
    t_weights = app_config.models_dir / "transcript" / "model.pt"
    if t_weights.exists():
        t_model.load_state_dict(torch.load(t_weights, map_location=device)["model_state_dict"])
    t_model.eval()

    v_proc = VideoProcessor()
    a_proc = AudioProcessor()
    t_proc = TextProcessor()
    vocab_p = app_config.models_dir / "transcript" / "vocab.json"
    if vocab_p.exists():
        with open(vocab_p, "r", encoding="utf-8") as f:
            t_proc.vocab = json.load(f)

    train_ds = MultimodalDataset(train_s, base_dir=manifest.parent, v_proc=v_proc, a_proc=a_proc, t_proc=t_proc)
    val_ds = MultimodalDataset(val_s, base_dir=manifest.parent, v_proc=v_proc, a_proc=a_proc, t_proc=t_proc)
    test_ds = MultimodalDataset(test_s, base_dir=manifest.parent, v_proc=v_proc, a_proc=a_proc, t_proc=t_proc)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    fusion_model = MultimodalFusionClassifier(cfg).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(fusion_model.parameters(), lr=cfg.learning_rate)

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, cfg.epochs + 1):
        fusion_model.train()
        total_loss = 0.0
        n_batches = 0

        for v_batch, a_batch, t_batch, mask_batch, labels in train_loader:
            v_batch = v_batch.to(device)
            a_batch = a_batch.to(device)
            t_batch = t_batch.to(device)
            mask_batch = mask_batch.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                # Extract fixed representations
                v_emb = v_model.extract_embedding(v_batch)
                a_emb = a_model.extract_embedding(a_batch)
                t_emb = t_model.extract_embedding(t_batch)

                # Modality-mask dropout during training to prevent mask-pattern overfitting
                if mask_batch.size(0) > 0:
                    for b_i in range(mask_batch.size(0)):
                        present = (mask_batch[b_i] > 0.5).nonzero(as_tuple=False).view(-1)
                        if present.numel() > 1 and torch.rand(1).item() < 0.30:
                            drop_idx = present[int(torch.randint(0, present.numel(), (1,)).item())]
                            mask_batch[b_i, drop_idx] = 0.0

            optimizer.zero_grad()
            logits = fusion_model(v_emb, a_emb, t_emb, mask_batch)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        train_loss = total_loss / max(1, n_batches)

        # Validation
        fusion_model.eval()
        total_val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for v_batch, a_batch, t_batch, mask_batch, labels in val_loader:
                v_batch, a_batch, t_batch, mask_batch, labels = (
                    v_batch.to(device),
                    a_batch.to(device),
                    t_batch.to(device),
                    mask_batch.to(device),
                    labels.to(device),
                )
                v_emb = v_model.extract_embedding(v_batch)
                a_emb = a_model.extract_embedding(a_batch)
                t_emb = t_model.extract_embedding(t_batch)
                logits = fusion_model(v_emb, a_emb, t_emb, mask_batch)
                loss = criterion(logits, labels)
                total_val_loss += loss.item()
                val_batches += 1

        val_loss = total_val_loss / max(1, val_batches)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if progress_callback:
            status_msg = f"Fusion Epoch {epoch}/{cfg.epochs}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}"
            progress_callback(epoch, cfg.epochs, train_loss, val_loss, status_msg)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"epoch": epoch, "model_state_dict": fusion_model.state_dict(), "val_loss": val_loss},
                out_dir / "model_best.pt",
            )

    # Save final model
    torch.save(
        {"epoch": cfg.epochs, "model_state_dict": fusion_model.state_dict(), "final_val_loss": best_val_loss},
        out_dir / "model.pt",
    )

    # Test set evaluation
    fusion_model.eval()
    y_true, y_pred, all_probs, latencies = [], [], [], []
    with torch.no_grad():
        for v_batch, a_batch, t_batch, mask_batch, labels in test_loader:
            v_batch, a_batch, t_batch, mask_batch, labels = (
                v_batch.to(device),
                a_batch.to(device),
                t_batch.to(device),
                mask_batch.to(device),
                labels.to(device),
            )
            v_emb = v_model.extract_embedding(v_batch)
            a_emb = a_model.extract_embedding(a_batch)
            t_emb = t_model.extract_embedding(t_batch)

            t0 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            logits = fusion_model(v_emb, a_emb, t_emb, mask_batch)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = probs.argmax(axis=1)

            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(preds.tolist())
            all_probs.append(probs)

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else None
    eval_report = ModelEvaluator.evaluate(
        y_true=y_true,
        y_pred=y_pred,
        y_probs=probs_arr,
        model_name="MultimodalFusionClassifier",
    )

    # Save metadata
    meta = {
        "model_type": "fusion",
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

    with open(out_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(asdict(eval_report), f, indent=2)

    return {"history": history, "evaluation": asdict(eval_report)}
