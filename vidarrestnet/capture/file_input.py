"""User-selected media and transcript file input adapter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

from vidarrestnet.capture.base import BaseCaptureAdapter, CaptureFrameData
from vidarrestnet.config import CaptureSourceType

logger = logging.getLogger("vidarrestnet.capture.file_input")


class FileInputAdapter(BaseCaptureAdapter):
    """Loads user-selected video files, audio files, or transcript documents."""

    def __init__(
        self,
        media_path: Optional[str] = None,
        transcript_path: Optional[str] = None,
        transcript_text: Optional[str] = None,
    ):
        self.media_path = Path(media_path) if media_path else None
        self.transcript_path = Path(transcript_path) if transcript_path else None
        self._is_active = False
        self._cap: Optional[cv2.VideoCapture] = None
        self._transcript_content: Optional[str] = transcript_text

        # If a video/media file is provided without an explicit transcript,
        # automatically check for companion text files with common naming conventions
        if self.media_path and not self.transcript_path and not self._transcript_content:
            candidates = [
                self.media_path.with_suffix(".txt"),
                self.media_path.parent / f"{self.media_path.stem}_transcript.txt",
                self.media_path.parent / f"{self.media_path.stem}.json",
            ]
            for cand in candidates:
                if cand.exists():
                    self.transcript_path = cand
                    logger.info(f"Automatically detected companion transcript: {cand}")
                    break

    def start_capture(self, consent_confirmed: bool) -> bool:
        if not consent_confirmed:
            logger.warning("File processing refused without user confirmation.")
            return False

        # Load transcript if provided
        if self.transcript_path and self.transcript_path.exists():
            try:
                self._transcript_content = self.transcript_path.read_text(encoding="utf-8")
                logger.info(f"Loaded transcript file: {self.transcript_path}")
            except Exception as e:
                logger.error(f"Failed to read transcript file: {e}")

        # Open video capture if video provided
        if self.media_path and self.media_path.exists():
            try:
                self._cap = cv2.VideoCapture(str(self.media_path))
                if not self._cap.isOpened():
                    logger.warning(f"Could not open media stream: {self.media_path}")
            except Exception as e:
                logger.error(f"Failed to initialize video capture from file: {e}")

        self._is_active = True
        return True

    def stop_capture(self) -> None:
        self._is_active = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._transcript_content = None
        logger.info("File input adapter released.")

    def is_active(self) -> bool:
        return self._is_active

    def read_latest(self) -> CaptureFrameData:
        if not self._is_active:
            return CaptureFrameData()

        frame: Optional[np.ndarray] = None
        if self._cap is not None and self._cap.isOpened():
            ret, raw_frame = self._cap.read()
            if ret and raw_frame is not None:
                frame = raw_frame
            else:
                # Rewind to start if end of video file reached
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, raw_frame = self._cap.read()
                if ret and raw_frame is not None:
                    frame = raw_frame

        return CaptureFrameData(
            frame=frame,
            audio=None,
            transcript_text=self._transcript_content,
        )

    def get_source_type(self) -> CaptureSourceType:
        return CaptureSourceType.FILE_INPUT

    def get_status_message(self) -> str:
        if not self._is_active:
            return "File input adapter inactive."
        return (
            f"Processing file input: Media={self.media_path.name if self.media_path else 'None'}, "
            f"Transcript={self.transcript_path.name if self.transcript_path else 'None'}."
        )
