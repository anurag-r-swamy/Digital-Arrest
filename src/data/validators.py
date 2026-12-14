"""Dataset validation logic for video, audio, transcript, and multimodal data."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

VALID_LABELS = {"Low", "Moderate", "High", "Critical"}
LABEL_TO_INT = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3}
INT_TO_LABEL = {0: "Low", 1: "Moderate", 2: "High", 3: "Critical"}

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
SUPPORTED_TEXT_EXTS = {".txt", ".json"}


@dataclass
class DatasetValidationResult:
    dataset_type: str
    is_valid: bool
    manifest_path: Path
    total_samples: int = 0
    valid_samples: int = 0
    corrupt_or_missing_samples: int = 0
    class_distribution: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class DatasetValidator:
    """Rigorous validator checking file existence, format compatibility, and label schema."""

    @staticmethod
    def validate_manifest_file(manifest_path: Path, expected_type: str) -> DatasetValidationResult:
        result = DatasetValidationResult(
            dataset_type=expected_type,
            is_valid=False,
            manifest_path=manifest_path,
        )

        if not manifest_path.exists():
            result.errors.append(f"Manifest file not found: {manifest_path}")
            return result

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            result.errors.append(f"Invalid JSON syntax in manifest: {e}")
            return result

        samples = data.get("samples", [])
        if not isinstance(samples, list):
            result.errors.append("Manifest 'samples' field must be a JSON array.")
            return result

        if len(samples) == 0:
            result.errors.append("Manifest contains 0 samples. Dataset is empty.")
            return result

        base_dir = manifest_path.parent
        valid_count = 0
        corrupt_count = 0
        dist: Dict[str, int] = {k: 0 for k in VALID_LABELS}
        seen_ids: Set[str] = set()

        for idx, item in enumerate(samples):
            if not isinstance(item, dict):
                result.errors.append(f"Sample #{idx} is not a valid JSON object.")
                corrupt_count += 1
                continue

            sample_id = str(item.get("id", f"sample_{idx}"))
            if sample_id in seen_ids:
                result.warnings.append(f"Duplicate sample id '{sample_id}' detected at index {idx}.")
            seen_ids.add(sample_id)

            label = item.get("label", "")
            if label not in VALID_LABELS:
                result.errors.append(f"Sample '{sample_id}' has invalid label '{label}'. Must be one of {VALID_LABELS}.")
                corrupt_count += 1
                continue

            dist[label] += 1

            # Validate type-specific files
            sample_valid = True
            if expected_type == "video":
                file_rel = item.get("video_file")
                if not file_rel:
                    result.errors.append(f"Sample '{sample_id}' missing 'video_file' attribute.")
                    sample_valid = False
                else:
                    target_file = base_dir / file_rel
                    if not target_file.exists():
                        result.errors.append(f"Sample '{sample_id}' video file missing on disk: {target_file}")
                        sample_valid = False
                    elif target_file.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
                        result.errors.append(f"Sample '{sample_id}' unsupported video format: {target_file.suffix}")
                        sample_valid = False

            elif expected_type == "audio":
                file_rel = item.get("audio_file")
                if not file_rel:
                    result.errors.append(f"Sample '{sample_id}' missing 'audio_file' attribute.")
                    sample_valid = False
                else:
                    target_file = base_dir / file_rel
                    if not target_file.exists():
                        result.errors.append(f"Sample '{sample_id}' audio file missing on disk: {target_file}")
                        sample_valid = False
                    elif target_file.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
                        result.errors.append(f"Sample '{sample_id}' unsupported audio format: {target_file.suffix}")
                        sample_valid = False

            elif expected_type == "transcript":
                text = item.get("text")
                file_rel = item.get("text_file")
                if not text and not file_rel:
                    result.errors.append(f"Sample '{sample_id}' must provide either 'text' or 'text_file'.")
                    sample_valid = False
                elif file_rel:
                    target_file = base_dir / file_rel
                    if not target_file.exists():
                        result.errors.append(f"Sample '{sample_id}' transcript file missing on disk: {target_file}")
                        sample_valid = False

            elif expected_type == "multimodal":
                v_file = item.get("video_file")
                a_file = item.get("audio_file")
                t_file = item.get("text_file")
                text = item.get("text")

                has_any = False
                if v_file:
                    if (base_dir / v_file).exists():
                        has_any = True
                    else:
                        result.warnings.append(f"Sample '{sample_id}' video file missing: {v_file}")
                if a_file:
                    if (base_dir / a_file).exists():
                        has_any = True
                    else:
                        result.warnings.append(f"Sample '{sample_id}' audio file missing: {a_file}")
                if t_file or text:
                    if text or (t_file and (base_dir / t_file).exists()):
                        has_any = True
                    else:
                        result.warnings.append(f"Sample '{sample_id}' transcript file missing: {t_file}")

                if not has_any:
                    result.errors.append(f"Sample '{sample_id}' has no valid modalities available.")
                    sample_valid = False

            if sample_valid:
                valid_count += 1
            else:
                corrupt_count += 1

        result.total_samples = len(samples)
        result.valid_samples = valid_count
        result.corrupt_or_missing_samples = corrupt_count
        result.class_distribution = dist
        result.is_valid = (corrupt_count == 0 and valid_count > 0)

        return result
