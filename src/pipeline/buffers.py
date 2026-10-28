"""Thread-safe queue and timestamped stream buffers for real-time input."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Lock
from typing import Generic, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass(frozen=True)
class FramePacket:
    """Video frame payload with stream-relative timestamp in seconds."""

    timestamp: float
    frame: np.ndarray


@dataclass(frozen=True)
class SyncedChunk:
    """Synchronized multimodal chunk for downstream branch inference."""

    start_time: float
    end_time: float
    frames: list[FramePacket]
    audio: np.ndarray
    sample_rate: int


class GracefulQueue(Generic[T]):
    """Bounded queue with cooperative close semantics."""

    def __init__(self, maxsize: int) -> None:
        self._queue: Queue[T] = Queue(maxsize=maxsize)
        self._closed = Event()

    def put(self, item: T, timeout: float = 0.1) -> bool:
        """Put an item unless the queue is closed, waiting briefly if full."""
        while not self._closed.is_set():
            try:
                self._queue.put(item, timeout=timeout)
                return True
            except Full:
                continue
        return False

    def get(self, timeout: float = 0.1) -> T | None:
        """Get an item, or ``None`` if closed and empty or timeout elapses."""
        if self._closed.is_set() and self._queue.empty():
            return None
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def close(self) -> None:
        """Prevent future puts and allow consumers to drain remaining items."""
        self._closed.set()

    def empty(self) -> bool:
        """Return ``True`` when no pending items exist."""
        return self._queue.empty()

    @property
    def closed(self) -> bool:
        """Return ``True`` when close has been requested."""
        return self._closed.is_set()


class AudioTimelineBuffer:
    """Timestamped rolling audio buffer for live chunk assembly."""

    def __init__(self, sample_rate: int, max_seconds: float = 30.0) -> None:
        self.sample_rate = sample_rate
        self._max_seconds = max_seconds
        self._segments: deque[tuple[float, float, np.ndarray]] = deque()
        self._lock = Lock()

    def append(self, start_time: float, samples: np.ndarray) -> None:
        """Append mono samples with their absolute stream start timestamp."""
        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            return
        end_time = start_time + (mono.size / float(self.sample_rate))
        with self._lock:
            self._segments.append((start_time, end_time, mono))
            cutoff = end_time - self._max_seconds
            while self._segments and self._segments[0][1] < cutoff:
                self._segments.popleft()

    def has_coverage(self, start_time: float, end_time: float) -> bool:
        """Return ``True`` if buffered samples cover the requested window."""
        with self._lock:
            if not self._segments:
                return False
            earliest = self._segments[0][0]
            latest = self._segments[-1][1]
        return earliest <= start_time and latest >= end_time

    def get_window(self, start_time: float, end_time: float) -> np.ndarray | None:
        """Return an exact-length audio window, or ``None`` if not yet covered."""
        if end_time <= start_time:
            raise ValueError("end_time must be greater than start_time.")
        window_size = int(round((end_time - start_time) * self.sample_rate))
        if window_size <= 0:
            raise ValueError("Requested window is too small.")
        if not self.has_coverage(start_time, end_time):
            return None

        output = np.zeros(window_size, dtype=np.float32)
        with self._lock:
            segments = list(self._segments)

        for segment_start, _, segment in segments:
            src_start = max(0, int(round((start_time - segment_start) * self.sample_rate)))
            dst_start = max(0, int(round((segment_start - start_time) * self.sample_rate)))
            if src_start >= segment.size or dst_start >= window_size:
                continue
            copy_len = min(segment.size - src_start, window_size - dst_start)
            if copy_len > 0:
                output[dst_start : dst_start + copy_len] = segment[src_start : src_start + copy_len]
        return output
