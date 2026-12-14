"""Dataset discovery, inventory scanning, and validation reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.config import app_config
from src.data.validators import DatasetValidationResult, DatasetValidator


@dataclass
class DatasetInventoryItem:
    modality: str
    directory: Path
    manifest_path: Path
    has_manifest: bool
    is_valid: bool
    status: str  # "READY_FOR_TRAINING", "EMPTY", "INVALID_DATASET", "NO_MANIFEST"
    total_samples: int = 0
    valid_samples: int = 0
    class_distribution: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class DatasetScanner:
    """Discovers datasets in the datasets/ directory and assesses training readiness."""

    def __init__(self, datasets_dir: Optional[Path] = None):
        self.datasets_dir = datasets_dir or app_config.datasets_dir

    def scan_all(self) -> Dict[str, DatasetInventoryItem]:
        """Scans all four modality directories and returns inventory items."""
        modalities = {
            "video": (self.datasets_dir / "video", "video"),
            "audio": (self.datasets_dir / "audio", "audio"),
            "transcript": (self.datasets_dir / "transcripts", "transcript"),
            "fusion": (self.datasets_dir / "multimodal", "multimodal"),
        }

        inventory = {}
        for key, (folder, mod_type) in modalities.items():
            folder.mkdir(parents=True, exist_ok=True)
            manifest = folder / "manifest.json"

            if not manifest.exists():
                inventory[key] = DatasetInventoryItem(
                    modality=key,
                    directory=folder,
                    manifest_path=manifest,
                    has_manifest=False,
                    is_valid=False,
                    status="NO_MANIFEST",
                    errors=[f"manifest.json is missing in {folder}."],
                )
            else:
                val_res = DatasetValidator.validate_manifest_file(manifest, mod_type)
                status = "READY_FOR_TRAINING" if val_res.is_valid else "INVALID_DATASET"
                if val_res.total_samples == 0:
                    status = "EMPTY"

                inventory[key] = DatasetInventoryItem(
                    modality=key,
                    directory=folder,
                    manifest_path=manifest,
                    has_manifest=True,
                    is_valid=val_res.is_valid,
                    status=status,
                    total_samples=val_res.total_samples,
                    valid_samples=val_res.valid_samples,
                    class_distribution=val_res.class_distribution,
                    errors=val_res.errors,
                    warnings=val_res.warnings,
                )

        return inventory

    @staticmethod
    def generate_manifest_template(modality: str, target_path: Path) -> None:
        """Generates a starter schema manifest template for users placing data."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if modality == "video":
            content = {
                "description": "Video dataset manifest for digital arrest scam detection",
                "version": "1.0",
                "samples": [
                    {"id": "vid_001", "video_file": "sample_call_1.mp4", "label": "Critical", "session_id": "sess_1"},
                    {"id": "vid_002", "video_file": "routine_meeting_1.mp4", "label": "Low", "session_id": "sess_2"}
                ]
            }
        elif modality == "audio":
            content = {
                "description": "Audio dataset manifest for digital arrest scam detection",
                "version": "1.0",
                "samples": [
                    {"id": "aud_001", "audio_file": "call_audio_1.wav", "label": "Critical", "session_id": "sess_1"},
                    {"id": "aud_002", "audio_file": "standup_audio_1.wav", "label": "Low", "session_id": "sess_2"}
                ]
            }
        elif modality == "transcript":
            content = {
                "description": "Transcript dataset manifest for digital arrest scam detection",
                "version": "1.0",
                "samples": [
                    {"id": "txt_001", "text": "This is CBI police inspector. You are under digital arrest. Transfer funds to safe account.", "label": "Critical", "session_id": "sess_1"},
                    {"id": "txt_002", "text": "Good morning team, let us review the sprint roadmap and updates.", "label": "Low", "session_id": "sess_2"}
                ]
            }
        else:  # multimodal
            content = {
                "description": "Multimodal aligned dataset manifest for VidArrestNet fusion",
                "version": "1.0",
                "samples": [
                    {
                        "id": "mm_001",
                        "video_file": "call_1.mp4",
                        "audio_file": "call_1.wav",
                        "text": "You are under digital arrest by Supreme Court order. Pay clearance fee immediately.",
                        "label": "Critical",
                        "session_id": "sess_1"
                    },
                    {
                        "id": "mm_002",
                        "video_file": "meeting_1.mp4",
                        "audio_file": "meeting_1.wav",
                        "text": "Reviewing documentation and unit tests for software release.",
                        "label": "Low",
                        "session_id": "sess_2"
                    }
                ]
            }
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(content, f, indent=2)
