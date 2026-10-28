"""Real-time synchronized input pipeline for file and live capture."""

from __future__ import annotations

import subprocess
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from typing import Literal

import numpy as np

from src.pipeline.buffers import AudioTimelineBuffer, FramePacket, GracefulQueue, SyncedChunk


def _load_cv2() -> object:
    """Import OpenCV lazily to keep module import lightweight."""
    try:
        import cv2 as cv2_module
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for video input handling.") from exc
    return cv2_module


@dataclass(frozen=True)
class InputConfig:
    """Runtime input configuration."""

    source: Literal["file", "live"] = "file"
    video_path: str = ""
    webcam_index: int = 0
    target_fps: float = 5.0
    sample_rate: int = 16000
    window_seconds: float = 4.0
    overlap: float = 0.5
    queue_size: int = 128
    max_audio_buffer_seconds: float = 30.0


class RealtimeInputPipeline:
    """Capture synchronized frame/audio windows into bounded thread-safe queues."""

    def __init__(self, config: InputConfig) -> None:
        if not 0.0 <= config.overlap < 1.0:
            raise ValueError("overlap must be in [0.0, 1.0).")
        self.config = config
        self.frame_queue: GracefulQueue[FramePacket] = GracefulQueue(maxsize=config.queue_size)
        self.chunk_queue: GracefulQueue[SyncedChunk] = GracefulQueue(maxsize=config.queue_size)
        self._stop_event = Event()
        self._finished_event = Event()
        self._threads: list[Thread] = []
        self._audio_timeline = AudioTimelineBuffer(
            sample_rate=config.sample_rate,
            max_seconds=config.max_audio_buffer_seconds,
        )
        self._file_audio: np.ndarray | None = None
        self._file_duration_seconds = 0.0

    def start(self) -> None:
        """Start producer and assembler threads."""
        self._stop_event.clear()
        self._finished_event.clear()
        if self.config.source == "file":
            self._prepare_file_audio()
            self._threads = [
                Thread(target=self._file_frame_producer, name="file-frame-producer", daemon=True),
                Thread(target=self._chunk_assembler, name="chunk-assembler", daemon=True),
            ]
        else:
            self._threads = [
                Thread(target=self._live_frame_producer, name="live-frame-producer", daemon=True),
                Thread(target=self._live_audio_producer, name="live-audio-producer", daemon=True),
                Thread(target=self._chunk_assembler, name="chunk-assembler", daemon=True),
            ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        """Request a graceful shutdown and close all queues."""
        self._stop_event.set()
        self.frame_queue.close()
        self.chunk_queue.close()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._finished_event.set()

    @property
    def is_finished(self) -> bool:
        """Return ``True`` when no additional chunks are expected."""
        return self._finished_event.is_set() and self.chunk_queue.empty()

    def get_chunk(self, timeout: float = 0.2) -> SyncedChunk | None:
        """Read one synchronized chunk from the output queue."""
        return self.chunk_queue.get(timeout=timeout)

    def _prepare_file_audio(self) -> None:
        video = Path(self.config.video_path)
        if not video.exists():
            raise FileNotFoundError(f"Video file not found: {video}")
        audio, duration = _extract_audio_from_video(video, self.config.sample_rate)
        self._file_audio = audio
        self._file_duration_seconds = duration

    def _file_frame_producer(self) -> None:
        """Read frames from file and emit 5-fps packets with timestamps."""
        cv2 = _load_cv2()
        capture = cv2.VideoCapture(self.config.video_path)
        try:
            fps_in = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps_in <= 0.0:
                fps_in = 25.0
            frame_idx = 0
            next_emit_time = 0.0
            emit_step = 1.0 / self.config.target_fps
            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp = frame_idx / fps_in
                frame_idx += 1
                if timestamp + 1e-6 < next_emit_time:
                    continue
                if not self.frame_queue.put(FramePacket(timestamp=timestamp, frame=frame)):
                    break
                next_emit_time += emit_step
        finally:
            capture.release()
            self.frame_queue.close()

    def _live_frame_producer(self) -> None:
        """Capture live webcam frames at configured FPS."""
        cv2 = _load_cv2()
        capture = cv2.VideoCapture(self.config.webcam_index)
        if not capture.isOpened():
            self.frame_queue.close()
            return
        start = time.monotonic()
        emit_step = 1.0 / self.config.target_fps
        next_emit = 0.0
        try:
            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                elapsed = time.monotonic() - start
                if elapsed + 1e-6 < next_emit:
                    time.sleep(min(emit_step, max(0.0, next_emit - elapsed)))
                    continue
                if not self.frame_queue.put(FramePacket(timestamp=elapsed, frame=frame)):
                    break
                next_emit += emit_step
        finally:
            capture.release()
            self.frame_queue.close()

    def _live_audio_producer(self) -> None:
        """Capture live mic audio as timestamped 16-kHz mono segments."""
        try:
            import sounddevice as sd
        except ImportError:
            return

        start = time.monotonic()
        sample_rate = self.config.sample_rate
        block_size = int(0.2 * sample_rate)

        def callback(indata: np.ndarray, frames: int, _time_info: object, status: object) -> None:
            del status
            if self._stop_event.is_set():
                raise sd.CallbackAbort
            if frames <= 0:
                return
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            end_ts = time.monotonic() - start
            start_ts = max(0.0, end_ts - (mono.size / sample_rate))
            self._audio_timeline.append(start_ts, mono)

        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            callback=callback,
        ):
            while not self._stop_event.is_set():
                time.sleep(0.05)

    def _chunk_assembler(self) -> None:
        """Build 4-second, 50%-overlap synchronized chunks."""
        window = self.config.window_seconds
        hop = window * (1.0 - self.config.overlap)
        frame_history: deque[FramePacket] = deque()
        next_window_start: float | None = None
        latest_frame_ts = 0.0
        frame_stream_closed = False

        while not self._stop_event.is_set():
            packet = self.frame_queue.get(timeout=0.1)
            if packet is not None:
                frame_history.append(packet)
                latest_frame_ts = packet.timestamp
                if next_window_start is None:
                    next_window_start = packet.timestamp
            elif self.frame_queue.closed and self.frame_queue.empty():
                frame_stream_closed = True

            if next_window_start is None:
                if frame_stream_closed:
                    break
                continue

            while next_window_start + window <= latest_frame_ts + 1e-6:
                start_time = next_window_start
                end_time = start_time + window
                frames = [frame for frame in frame_history if start_time <= frame.timestamp < end_time]
                if not frames:
                    break
                audio = self._window_audio(start_time, end_time)
                if audio is None:
                    break
                chunk = SyncedChunk(
                    start_time=start_time,
                    end_time=end_time,
                    frames=frames,
                    audio=audio,
                    sample_rate=self.config.sample_rate,
                )
                if not self.chunk_queue.put(chunk):
                    self._finished_event.set()
                    return
                next_window_start += hop
                prune_before = next_window_start - window
                while frame_history and frame_history[0].timestamp < prune_before:
                    frame_history.popleft()

            if frame_stream_closed and self.config.source == "file":
                break

        self._finished_event.set()
        self.chunk_queue.close()

    def _window_audio(self, start_time: float, end_time: float) -> np.ndarray | None:
        """Return an exact window from file audio or live timeline."""
        if self.config.source == "file":
            if self._file_audio is None:
                return None
            start = int(round(start_time * self.config.sample_rate))
            end = int(round(end_time * self.config.sample_rate))
            audio = np.zeros(end - start, dtype=np.float32)
            src_start = max(0, start)
            src_end = min(end, self._file_audio.size)
            if src_end > src_start:
                dst_start = src_start - start
                dst_end = dst_start + (src_end - src_start)
                audio[dst_start:dst_end] = self._file_audio[src_start:src_end]
            return audio
        return self._audio_timeline.get_window(start_time, end_time)


def _extract_audio_from_video(video_path: Path, sample_rate: int) -> tuple[np.ndarray, float]:
    """Extract 16-kHz mono WAV with ffmpeg; fallback to silence on failure."""
    cv2 = _load_cv2()
    capture = cv2.VideoCapture(str(video_path))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    if fps <= 0.0:
        fps = 25.0
    duration = frame_count / fps if frame_count > 0 else 0.0
    expected_samples = int(round(duration * sample_rate))

    temp_wav: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temp_wav = Path(handle.name)
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            str(temp_wav),
        ]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0 or temp_wav.stat().st_size == 0:
            return np.zeros(expected_samples, dtype=np.float32), duration

        import wave

        with wave.open(str(temp_wav), "rb") as wav_file:
            channels = wav_file.getnchannels()
            width = wav_file.getsampwidth()
            rate = wav_file.getframerate()
            raw = wav_file.readframes(wav_file.getnframes())
        if channels != 1 or rate != sample_rate:
            return np.zeros(expected_samples, dtype=np.float32), duration
        if width == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif width == 4:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            return np.zeros(expected_samples, dtype=np.float32), duration
        return data, max(duration, data.size / float(sample_rate))
    except Exception:
        return np.zeros(expected_samples, dtype=np.float32), duration
    finally:
        if temp_wav is not None and temp_wav.exists():
            temp_wav.unlink(missing_ok=True)
