"""Tests for synchronized file-input chunking."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from src.pipeline.realtime import InputConfig, RealtimeInputPipeline


def _write_sample_video(path: Path, fps: int = 20, seconds: int = 6) -> None:
    """Create a short synthetic video for pipeline tests."""
    cv2 = pytest.importorskip("cv2")
    width, height = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to open test video writer.")
    total = fps * seconds
    for frame_idx in range(total):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        x = int((frame_idx / max(1, total - 1)) * (width - 40))
        image[80:120, x : x + 40] = (255, 255, 255)
        writer.write(image)
    writer.release()


def test_file_pipeline_produces_synced_chunks(tmp_path: Path) -> None:
    """File input should emit 4-second chunks with 50% overlap."""
    video_path = tmp_path / "sample.avi"
    _write_sample_video(video_path, fps=20, seconds=6)

    config = InputConfig(
        source="file",
        video_path=str(video_path),
        target_fps=5.0,
        sample_rate=16000,
        window_seconds=4.0,
        overlap=0.5,
        queue_size=16,
    )
    pipeline = RealtimeInputPipeline(config)
    pipeline.start()

    chunks = []
    deadline = time.time() + 8.0
    while time.time() < deadline:
        chunk = pipeline.get_chunk(timeout=0.2)
        if chunk is not None:
            chunks.append(chunk)
            continue
        if pipeline.is_finished:
            break

    pipeline.stop()

    assert len(chunks) == 2
    first, second = chunks
    assert abs(first.start_time - 0.0) < 0.2
    assert abs(first.end_time - 4.0) < 0.25
    assert abs(second.start_time - 2.0) < 0.25
    assert abs(second.end_time - 6.0) < 0.3
    assert first.audio.shape[0] == 64000
    assert second.audio.shape[0] == 64000
    assert 18 <= len(first.frames) <= 22
    assert 18 <= len(second.frames) <= 22
