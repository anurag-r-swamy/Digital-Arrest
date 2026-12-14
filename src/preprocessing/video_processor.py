"""Video preprocessing: frame extraction, 5 FPS sampling, resizing, and normalization."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np
import torch

logger = logging.getLogger("preprocessing.video")


class VideoProcessor:
    """Extracts, samples (5 FPS), resizes to 224x224, and normalizes video frames for model training/inference."""

    def __init__(self, target_size: int = 224, target_fps: int = 5, num_frames: int = 16):
        self.target_size = target_size
        self.target_fps = target_fps
        self.num_frames = num_frames
        # ImageNet mean and std
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Resizes frame to target_size x target_size and applies ImageNet normalization."""
        if frame is None or frame.size == 0:
            return np.zeros((self.target_size, self.target_size, 3), dtype=np.float32)

        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        elif frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(frame, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)
        norm_frame = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        return norm_frame

    def extract_frames_from_file(self, video_path: Union[str, Path]) -> torch.Tensor:
        """Samples frames at target_fps up to num_frames from a video file.

        Returns tensor of shape (num_frames, 3, target_size, target_size).
        """
        path = str(video_path)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            logger.warning(f"Failed to open video file: {video_path}")
            return torch.zeros((self.num_frames, 3, self.target_size, self.target_size), dtype=torch.float32)

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_interval = max(1, int(round(native_fps / self.target_fps)))

        sampled_frames: List[np.ndarray] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame_idx % frame_interval == 0:
                sampled_frames.append(self.preprocess_frame(frame))
                if len(sampled_frames) >= self.num_frames:
                    break
            frame_idx += 1

        cap.release()

        if len(sampled_frames) == 0:
            sampled_frames = [np.zeros((self.target_size, self.target_size, 3), dtype=np.float32)]

        # Pad or sample up to num_frames
        while len(sampled_frames) < self.num_frames:
            sampled_frames.append(sampled_frames[-1])

        # (num_frames, H, W, C) -> (num_frames, C, H, W)
        tensor_frames = np.stack(sampled_frames[:self.num_frames], axis=0)
        tensor_frames = np.transpose(tensor_frames, (0, 3, 1, 2))
        return torch.tensor(tensor_frames, dtype=torch.float32)
