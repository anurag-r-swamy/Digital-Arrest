"""Unit tests for dataset manifest validation and session-grouped splitting."""

import json
from pathlib import Path
import pytest

from src.data.dataset_scanner import DatasetScanner
from src.data.splitters import split_dataset_grouped
from src.data.validators import DatasetValidator


def test_manifest_validation_detects_invalid_labels(tmp_path: Path):
    manifest_p = tmp_path / "manifest.json"
    data = {
        "samples": [
            {"id": "1", "label": "Critical", "text": "Arrest warrant issued"},
            {"id": "2", "label": "INVALID_LABEL", "text": "Ordinary conversation"},
        ]
    }
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(data, f)

    res = DatasetValidator.validate_manifest_file(manifest_p, "transcript")
    assert res.is_valid is False
    assert res.corrupt_or_missing_samples == 1
    assert any("INVALID_LABEL" in err for err in res.errors)


def test_manifest_validation_detects_missing_files(tmp_path: Path):
    manifest_p = tmp_path / "manifest.json"
    data = {
        "samples": [
            {"id": "1", "label": "Critical", "video_file": "missing_video.mp4"},
        ]
    }
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(data, f)

    res = DatasetValidator.validate_manifest_file(manifest_p, "video")
    assert res.is_valid is False
    assert any("missing on disk" in err for err in res.errors)


def test_session_grouped_splitting_prevents_leakage():
    samples = [
        {"id": "s1_chunk1", "session_id": "call_alpha", "label": "Critical"},
        {"id": "s1_chunk2", "session_id": "call_alpha", "label": "Critical"},
        {"id": "s2_chunk1", "session_id": "call_beta", "label": "Low"},
        {"id": "s2_chunk2", "session_id": "call_beta", "label": "Low"},
        {"id": "s3_chunk1", "session_id": "call_gamma", "label": "High"},
        {"id": "s3_chunk2", "session_id": "call_gamma", "label": "High"},
    ]

    tr, val, ts = split_dataset_grouped(samples, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)

    tr_sessions = {s["session_id"] for s in tr}
    val_sessions = {s["session_id"] for s in val}
    ts_sessions = {s["session_id"] for s in ts}

    # Verify ZERO session overlap between train, val, and test sets
    assert len(tr_sessions.intersection(val_sessions)) == 0
    assert len(tr_sessions.intersection(ts_sessions)) == 0
    assert len(val_sessions.intersection(ts_sessions)) == 0
