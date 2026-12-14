"""Demuxes video frames and audio tracks directly from video/audio files using PyAV and OpenCV."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import av
import cv2
import numpy as np

logger = logging.getLogger("capture.media_extractor")


class MediaExtractor:
    """Extracts synchronized visual frames, 16kHz audio, and metadata from video/audio containers."""

    @staticmethod
    def inspect_file(file_path: Union[str, Path]) -> Dict[str, Union[bool, float, str, int]]:
        path = Path(file_path)
        if not path.exists():
            return {"valid": False, "error": "File does not exist"}

        try:
            container = av.open(str(path))
            has_video = any(s.type == "video" for s in container.streams)
            has_audio = any(s.type == "audio" for s in container.streams)
            duration_sec = float(container.duration / av.time_base) if container.duration else 0.0
            container.close()

            return {
                "valid": True,
                "file_name": path.name,
                "has_video": has_video,
                "has_audio": has_audio,
                "duration_sec": duration_sec,
            }
        except Exception as e:
            logger.warning(f"Failed to inspect media file {file_path}: {e}")
            return {"valid": False, "error": str(e)}

    @staticmethod
    def extract_audio_16k(file_path: Union[str, Path], target_sr: int = 16000) -> np.ndarray:
        """Extracts 16kHz mono float32 audio from any supported media container."""
        try:
            container = av.open(str(file_path))
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                container.close()
                return np.zeros(0, dtype=np.float32)

            resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
            chunks = []
            for frame in container.decode(audio_streams[0]):
                resampled = resampler.resample(frame)
                if resampled:
                    for rf in resampled:
                        chunks.append(rf.to_ndarray()[0])

            container.close()
            if not chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(chunks)
        except Exception as e:
            logger.warning(f"Error extracting audio from {file_path}: {e}")
            return np.zeros(0, dtype=np.float32)

    @staticmethod
    def extract_video_frames(
        file_path: Union[str, Path],
        target_size: int = 224,
        target_fps: int = 5,
        max_frames: int = 16,
    ) -> List[np.ndarray]:
        """Extracts sampled frames at target_fps resized to target_size."""
        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            return []

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_interval = max(1, int(round(native_fps / target_fps)))

        frames = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if idx % frame_interval == 0:
                resized = cv2.resize(frame, (target_size, target_size), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
                if len(frames) >= max_frames:
                    break
            idx += 1

        cap.release()
        return frames

    @staticmethod
    def find_companion_transcript(file_path: Union[str, Path]) -> Optional[str]:
        """Searches for companion .txt transcript files matching the media file stem."""
        p = Path(file_path)
        candidates = [
            p.with_suffix(".txt"),
            p.parent / f"{p.stem}_transcript.txt",
            p.parent / f"{p.stem}.json",
        ]
        for cand in candidates:
            if cand.exists():
                try:
                    if cand.suffix == ".json":
                        with open(cand, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            return data.get("text", "")
                    else:
                        return cand.read_text(encoding="utf-8")
                except Exception:
                    continue
        return None
