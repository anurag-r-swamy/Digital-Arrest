"""Dataset manifest schema, validation, and sample definitions."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vidarrestnet.config import RiskLevel

VALID_LABELS = {RiskLevel.LOW.value, RiskLevel.MODERATE.value, RiskLevel.HIGH.value, RiskLevel.CRITICAL.value}


@dataclass
class DatasetSample:
    sample_id: str
    label: str
    transcript_text: Optional[str] = None
    transcript_file: Optional[str] = None
    video_file: Optional[str] = None
    audio_file: Optional[str] = None
    source_description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    is_valid: bool
    total_samples: int
    valid_samples: int
    invalid_samples: int
    missing_files_count: int
    errors: List[str]
    warnings: List[str]


class ManifestManager:
    """Manages creation, loading, and rigorous validation of multimodal dataset manifests."""

    @staticmethod
    def load_manifest(manifest_path: Path) -> List[DatasetSample]:
        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        samples: List[DatasetSample] = []
        for item in data.get("samples", []):
            samples.append(
                DatasetSample(
                    sample_id=str(item.get("sample_id", "")),
                    label=str(item.get("label", "")).upper(),
                    transcript_text=item.get("transcript_text"),
                    transcript_file=item.get("transcript_file"),
                    video_file=item.get("video_file"),
                    audio_file=item.get("audio_file"),
                    source_description=item.get("source_description", ""),
                    metadata=item.get("metadata", {}),
                )
            )
        return samples

    @staticmethod
    def save_manifest(manifest_path: Path, samples: List[DatasetSample], description: str = "") -> None:
        manifest_path = Path(manifest_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "description": description,
            "version": "1.0",
            "samples": [asdict(s) for s in samples],
        }
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def validate_manifest(manifest_path: Path, base_dir: Optional[Path] = None) -> ValidationReport:
        errors: List[str] = []
        warnings: List[str] = []
        manifest_path = Path(manifest_path)
        base = base_dir or manifest_path.parent

        if not manifest_path.exists():
            return ValidationReport(
                is_valid=False,
                total_samples=0,
                valid_samples=0,
                invalid_samples=0,
                missing_files_count=0,
                errors=[f"Manifest file does not exist: {manifest_path}"],
                warnings=[],
            )

        try:
            samples = ManifestManager.load_manifest(manifest_path)
        except Exception as e:
            return ValidationReport(
                is_valid=False,
                total_samples=0,
                valid_samples=0,
                invalid_samples=0,
                missing_files_count=0,
                errors=[f"Failed to parse JSON manifest: {e}"],
                warnings=[],
            )

        valid_count = 0
        invalid_count = 0
        missing_files = 0

        for s in samples:
            sample_errors = []
            if not s.sample_id:
                sample_errors.append("Missing sample_id")
            if s.label not in VALID_LABELS:
                sample_errors.append(f"Invalid label '{s.label}' (must be one of {VALID_LABELS})")

            # Check transcript
            if not s.transcript_text and not s.transcript_file:
                warnings.append(f"Sample {s.sample_id} provides neither transcript_text nor transcript_file")
            elif s.transcript_file:
                tf_path = base / s.transcript_file
                if not tf_path.exists():
                    sample_errors.append(f"Transcript file not found: {s.transcript_file}")
                    missing_files += 1

            # Check video
            if s.video_file:
                vf_path = base / s.video_file
                if not vf_path.exists():
                    sample_errors.append(f"Video file not found: {s.video_file}")
                    missing_files += 1

            # Check audio
            if s.audio_file:
                af_path = base / s.audio_file
                if not af_path.exists():
                    sample_errors.append(f"Audio file not found: {s.audio_file}")
                    missing_files += 1

            if sample_errors:
                invalid_count += 1
                errors.extend([f"[{s.sample_id}]: {err}" for err in sample_errors])
            else:
                valid_count += 1

        is_valid = (invalid_count == 0 and len(samples) > 0)
        return ValidationReport(
            is_valid=is_valid,
            total_samples=len(samples),
            valid_samples=valid_count,
            invalid_samples=invalid_count,
            missing_files_count=missing_files,
            errors=errors,
            warnings=warnings,
        )
