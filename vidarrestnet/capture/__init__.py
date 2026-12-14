"""Authorized Windows capture package for VidArrestNet."""

from vidarrestnet.capture.base import BaseCaptureAdapter, CaptureFrameData
from vidarrestnet.capture.file_input import FileInputAdapter
from vidarrestnet.capture.microphone import MicrophoneCaptureAdapter
from vidarrestnet.capture.mock_stream import MockDemoStreamAdapter
from vidarrestnet.capture.screen import WindowScreenCaptureAdapter

__all__ = [
    "BaseCaptureAdapter",
    "CaptureFrameData",
    "WindowScreenCaptureAdapter",
    "MicrophoneCaptureAdapter",
    "FileInputAdapter",
    "MockDemoStreamAdapter",
]
