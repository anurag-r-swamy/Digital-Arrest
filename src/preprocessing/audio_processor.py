"""Audio preprocessing: demuxing from video, resampling to 16kHz mono, and Log-Mel Spectrogram extraction."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Tuple, Union
import av
import numpy as np
import torch

logger = logging.getLogger("preprocessing.audio")


class AudioProcessor:
    """Extracts audio from video/audio files, converts to 16kHz mono, and computes Log-Mel Spectrograms."""

    def __init__(
        self,
        target_sr: int = 16000,
        n_mels: int = 64,
        n_fft: int = 1024,
        hop_length: int = 512,
        duration_sec: float = 5.0,
    ):
        self.target_sr = target_sr
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.duration_sec = duration_sec
        self.target_samples = int(self.target_sr * self.duration_sec)

        # Precompute Mel filterbank matrix
        self.mel_basis = self._build_mel_basis()

    def _hz_to_mel(self, hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(self, mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def _build_mel_basis(self) -> np.ndarray:
        n_filters = self.n_mels
        low_mel = self._hz_to_mel(0)
        high_mel = self._hz_to_mel(self.target_sr / 2.0)
        mel_pts = np.linspace(low_mel, high_mel, n_filters + 2)
        hz_pts = [self._mel_to_hz(m) for m in mel_pts]
        bin_pts = np.floor((self.n_fft + 1) * np.array(hz_pts) / self.target_sr).astype(int)

        fbank = np.zeros((n_filters, int(self.n_fft // 2 + 1)), dtype=np.float32)
        for m in range(1, n_filters + 1):
            f_prev = bin_pts[m - 1]
            f_curr = bin_pts[m]
            f_next = bin_pts[m + 1]

            for k in range(f_prev, f_curr):
                if f_curr != f_prev:
                    fbank[m - 1, k] = (k - f_prev) / (f_curr - f_prev)
            for k in range(f_curr, f_next):
                if f_next != f_curr:
                    fbank[m - 1, k] = (f_next - k) / (f_next - f_curr)

        return fbank

    def extract_audio_from_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """Demuxes audio streams from video or audio containers using PyAV."""
        path = str(file_path)
        try:
            container = av.open(path)
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                container.close()
                return np.zeros(0, dtype=np.float32)

            resampler = av.AudioResampler(format="fltp", layout="mono", rate=self.target_sr)
            audio_chunks = []

            for frame in container.decode(audio_streams[0]):
                resampled_frames = resampler.resample(frame)
                if resampled_frames:
                    for rf in resampled_frames:
                        audio_chunks.append(rf.to_ndarray()[0])

            container.close()
            if not audio_chunks:
                return np.zeros(0, dtype=np.float32)

            full_audio = np.concatenate(audio_chunks)
            return full_audio
        except Exception as e:
            logger.warning(f"Error decoding audio from {file_path}: {e}")
            return np.zeros(0, dtype=np.float32)

    def compute_log_mel_spectrogram(self, audio: np.ndarray) -> torch.Tensor:
        """Computes standardized (1, n_mels, time_steps) Log-Mel Spectrogram."""
        if audio is None or len(audio) == 0:
            audio = np.zeros(self.target_samples, dtype=np.float32)

        # Pad or truncate to target duration
        if len(audio) < self.target_samples:
            audio = np.pad(audio, (0, self.target_samples - len(audio)), mode="constant")
        else:
            audio = audio[:self.target_samples]

        # STFT via NumPy
        num_frames = 1 + (len(audio) - self.n_fft) // self.hop_length
        if num_frames < 1:
            num_frames = 1
            audio = np.pad(audio, (0, self.n_fft), mode="constant")

        window = np.hanning(self.n_fft)
        stft_matrix = []
        for i in range(num_frames):
            start = i * self.hop_length
            chunk = audio[start:start + self.n_fft]
            if len(chunk) < self.n_fft:
                chunk = np.pad(chunk, (0, self.n_fft - len(chunk)))
            spec = np.fft.rfft(chunk * window)
            stft_matrix.append(np.abs(spec) ** 2)

        power_spec = np.array(stft_matrix).T  # (freq_bins, time_frames)
        mel_spec = np.dot(self.mel_basis, power_spec)
        mel_spec = np.maximum(mel_spec, 1e-6)
        log_mel = np.log10(mel_spec)

        # Normalize mean 0, std 1
        log_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-6)

        # Output shape: (1, n_mels, time_frames)
        return torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0)
