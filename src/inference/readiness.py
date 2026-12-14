"""Model readiness, weight verification, and validation status checker."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import torch

from src.config import app_config
from src.fusion.fusion_model import MultimodalFusionClassifier
from src.training.audio_model import AudioScamClassifier
from src.training.transcript_model import TranscriptScamClassifier
from src.training.video_model import VideoScamClassifier


@dataclass
class ModelStatusReport:
    model_name: str
    is_ready: bool
    status: str  # "READY", "TRAINING_REQUIRED", "CORRUPTED"
    weights_path: Path
    weights_exist: bool
    version: str = "Unversioned"
    last_trained: str = "Never"
    test_accuracy: Optional[float] = None
    test_macro_f1: Optional[float] = None
    notes: str = ""


class ModelReadinessManager:
    """Inspects saved model artifacts and decides whether prediction can be safely enabled."""

    @classmethod
    def check_model_status(cls, model_type: str) -> ModelStatusReport:
        models_dir = app_config.models_dir / model_type
        weights_p = models_dir / "model.pt"
        meta_p = models_dir / "metadata.json"
        eval_p = models_dir / "evaluation.json"

        if not weights_p.exists():
            return ModelStatusReport(
                model_name=model_type.capitalize(),
                is_ready=False,
                status="TRAINING_REQUIRED",
                weights_path=weights_p,
                weights_exist=False,
                notes="Model weights not found. You must train this model before predictions can be enabled.",
            )

        # Validate checkpoint integrity by attempting a state_dict load
        try:
            device = torch.device("cpu")
            checkpoint = torch.load(weights_p, map_location=device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)

            if model_type == "video":
                m = VideoScamClassifier(app_config.video)
            elif model_type == "audio":
                m = AudioScamClassifier(app_config.audio)
            elif model_type == "transcript":
                m = TranscriptScamClassifier(app_config.transcript)
            else:  # fusion
                m = MultimodalFusionClassifier(app_config.fusion)

            m.load_state_dict(state_dict)

            # Read metadata if present
            version = "1.0"
            last_trained = checkpoint.get("timestamp", "Available")
            test_acc = None
            test_f1 = None

            if meta_p.exists():
                with open(meta_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    version = meta.get("version", version)
                    test_acc = meta.get("test_accuracy")
                    test_f1 = meta.get("test_macro_f1")

            if eval_p.exists() and (test_acc is None or test_f1 is None):
                with open(eval_p, "r", encoding="utf-8") as f:
                    ev = json.load(f)
                    test_acc = ev.get("accuracy")
                    test_f1 = ev.get("macro_f1")
                    last_trained = ev.get("timestamp", last_trained)

            return ModelStatusReport(
                model_name=model_type.capitalize(),
                is_ready=True,
                status="READY",
                weights_path=weights_p,
                weights_exist=True,
                version=version,
                last_trained=last_trained,
                test_accuracy=test_acc,
                test_macro_f1=test_f1,
                notes="Model weights verified and ready for live/file inference.",
            )
        except Exception as e:
            return ModelStatusReport(
                model_name=model_type.capitalize(),
                is_ready=False,
                status="CORRUPTED",
                weights_path=weights_p,
                weights_exist=True,
                notes=f"Failed to load model weights: {e}",
            )

    @classmethod
    def check_all_readiness(cls) -> Dict[str, ModelStatusReport]:
        return {
            "video": cls.check_model_status("video"),
            "audio": cls.check_model_status("audio"),
            "transcript": cls.check_model_status("transcript"),
            "fusion": cls.check_model_status("fusion"),
        }
