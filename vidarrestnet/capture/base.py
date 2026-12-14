"""Base interface for authorized Windows capture adapters."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Optional
import numpy as np

from vidarrestnet.config import CaptureSourceType


@dataclass
class CaptureFrameData:
    frame: Optional[np.ndarray] = None
    audio: Optional[np.ndarray] = None
    transcript_text: Optional[str] = None
    timestamp: float = 0.0


class BaseCaptureAdapter(abc.ABC):
    """Abstract base class for all authorized media and context capture sources."""

    @abc.abstractmethod
    def start_capture(self, consent_confirmed: bool) -> bool:
        """Starts capturing authorized stream. Must enforce user consent confirmation."""
        pass

    @abc.abstractmethod
    def stop_capture(self) -> None:
        """Stops active capture immediately and releases system handles."""
        pass

    @abc.abstractmethod
    def is_active(self) -> bool:
        """Returns True if capture is currently active and permitted."""
        pass

    @abc.abstractmethod
    def read_latest(self) -> CaptureFrameData:
        """Returns the most recent frame, audio, and transcript segment."""
        pass

    @abc.abstractmethod
    def get_source_type(self) -> CaptureSourceType:
        """Returns the capture source enum."""
        pass

    @abc.abstractmethod
    def get_status_message(self) -> str:
        """Human-readable status and consent description."""
        pass
