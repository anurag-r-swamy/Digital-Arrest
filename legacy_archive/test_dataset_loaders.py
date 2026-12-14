"""Unit tests for dataset manifest validation, loading, splits, and metrics."""

import json
from pathlib import Path
import pytest

from vidarrestnet.dataset.evaluation import ModelEvaluator
from vidarrestnet.dataset.loaders import MultimodalDataset
from vidarrestnet.dataset.manifest import DatasetSample, ManifestManager
from vidarrestnet.dataset.splits import split_dataset


def test_manifest_validation_and_loading(tmp_path: Path):
    manifest_file = tmp_path / "manifest.json"
    samples = [
        DatasetSample(sample_id="s1", label="LOW", transcript_text="Routine conversation"),
        DatasetSample(sample_id="s2", label="CRITICAL", transcript_text="Transfer money right now"),
        DatasetSample(sample_id="s3", label="INVALID_LABEL", transcript_text="Unknown"),
    ]
    ManifestManager.save_manifest(manifest_file, samples, description="Test manifest")

    report = ManifestManager.validate_manifest(manifest_file)
    assert report.total_samples == 3
    assert report.valid_samples == 2
    assert report.invalid_samples == 1
    assert report.is_valid is False
    assert any("INVALID_LABEL" in err for err in report.errors)


def test_dataset_splits_reproducibility():
    samples = [
        DatasetSample(sample_id=f"sample_{i}", label="LOW" if i % 2 == 0 else "HIGH", transcript_text=f"Text {i}")
        for i in range(20)
    ]
    train1, val1, test1 = split_dataset(samples, seed=123)
    train2, val2, test2 = split_dataset(samples, seed=123)

    assert [s.sample_id for s in train1] == [s.sample_id for s in train2]
    assert [s.sample_id for s in val1] == [s.sample_id for s in val2]
    assert [s.sample_id for s in test1] == [s.sample_id for s in test2]


def test_multimodal_dataset_getitem():
    samples = [
        DatasetSample(sample_id="s1", label="CRITICAL", transcript_text="Digital arrest warrant issued"),
        DatasetSample(sample_id="s2", label="LOW", transcript_text="Routine standup"),
    ]
    ds = MultimodalDataset(samples)
    assert len(ds) == 2

    v, a, s, m, label = ds[0]
    assert v.shape == (256,)
    assert a.shape == (128,)
    assert s.shape == (64,)
    assert m.shape == (32,)
    assert label.item() == 3  # CRITICAL = 3


def test_model_evaluator_metrics():
    y_true = [0, 1, 2, 3, 3, 2, 0, 1]
    y_pred = [0, 1, 2, 3, 2, 2, 0, 1]
    latencies = [1.2, 1.5, 2.0, 1.1, 1.3, 1.4, 1.0, 1.1]

    metrics = ModelEvaluator.evaluate_predictions(y_true, y_pred, latencies)
    assert metrics.total_samples == 8
    assert metrics.accuracy > 0.8
    assert metrics.f1_macro > 0.8
    assert metrics.average_latency_ms > 0
    assert len(metrics.confusion_matrix) == 4
