"""Audio processing, MFCC feature extraction, and acoustic encoder modality."""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger("vidarrestnet.modalities.audio")


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def compute_mfcc(
    signal: np.ndarray,
    sample_rate: int = 16000,
    n_mfcc: int = 40,
    n_fft: int = 512,
    hop_length: int = 256,
) -> np.ndarray:
    """Computes Mel-Frequency Cepstral Coefficients (MFCCs) using pure NumPy.

    Guarantees consistent 40-coefficient output without external binary dependencies.
    """
    if len(signal) == 0:
        return np.zeros((n_mfcc, 1), dtype=np.float32)

    # 1. Pre-emphasis filter
    pre_emphasis = 0.97
    emphasized_signal = np.append(signal[0], signal[1:] - pre_emphasis * signal[:-1])

    # 2. Framing
    signal_length = len(emphasized_signal)
    if signal_length < n_fft:
        emphasized_signal = np.pad(emphasized_signal, (0, n_fft - signal_length), mode="constant")
        signal_length = len(emphasized_signal)

    num_frames = max(1, int(math.floor((signal_length - n_fft) / hop_length) + 1))
    indices = (
        np.tile(np.arange(0, n_fft), (num_frames, 1)) +
        np.tile(np.arange(0, num_frames * hop_length, hop_length), (n_fft, 1)).T
    )
    frames = emphasized_signal[indices.astype(np.int32, copy=False)]

    # 3. Windowing (Hamming)
    frames *= np.hamming(n_fft)

    # 4. Magnitude FFT & Power Spectrum
    mag_frames = np.absolute(np.fft.rfft(frames, n_fft))
    pow_frames = (1.0 / n_fft) * (mag_frames ** 2)

    # 5. Filter Banks
    n_filters = max(n_mfcc, 40)
    low_freq_mel = _hz_to_mel(0)
    high_freq_mel = _hz_to_mel(sample_rate / 2.0)
    mel_points = np.linspace(low_freq_mel, high_freq_mel, n_filters + 2)
    hz_points = np.array([_mel_to_hz(m) for m in mel_points])
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((n_filters, int(np.floor(n_fft / 2 + 1))))
    for m in range(1, n_filters + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]

        for k in range(f_m_minus, f_m):
            if f_m != f_m_minus:
                fbank[m - 1, k] = (k - bin_points[m - 1]) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            if f_m_plus != f_m:
                fbank[m - 1, k] = (bin_points[m + 1] - k) / (f_m_plus - f_m)

    filter_banks = np.dot(pow_frames, fbank.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    filter_banks = 20 * np.log10(filter_banks)

    # 6. Discrete Cosine Transform (DCT-II)
    mfcc = np.zeros((num_frames, n_mfcc))
    for i in range(num_frames):
        for k in range(n_mfcc):
            mfcc[i, k] = np.sum(
                filter_banks[i, :] * np.cos(math.pi * k * (2 * np.arange(n_filters) + 1) / (2.0 * n_filters))
            )

    return mfcc.T.astype(np.float32)


class AudioProcessor:
    """Processes incoming audio streams into standardized 16kHz mono audio and extracts acoustic embeddings."""

    def __init__(self, target_sample_rate: int = 16000, n_mfcc: int = 40, embedding_dim: int = 128):
        self.target_sample_rate = target_sample_rate
        self.n_mfcc = n_mfcc
        self.embedding_dim = embedding_dim

    def resample_to_16k_mono(self, audio_data: np.ndarray, original_sr: int) -> np.ndarray:
        """Converts multi-channel or non-16kHz audio to 16kHz mono."""
        if audio_data is None or len(audio_data) == 0:
            return np.zeros(0, dtype=np.float32)

        # Convert to float32 in [-1.0, 1.0] if integer format
        if np.issubdtype(audio_data.dtype, np.integer):
            max_val = float(np.iinfo(audio_data.dtype).max)
            audio_data = audio_data.astype(np.float32) / max_val
        else:
            audio_data = audio_data.astype(np.float32)

        # Convert stereo to mono by averaging channels
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=-1)

        # Resample if sample rate differs
        if original_sr != self.target_sample_rate and original_sr > 0:
            new_length = int(len(audio_data) * (self.target_sample_rate / original_sr))
            indices = np.linspace(0, len(audio_data) - 1, new_length)
            audio_data = np.interp(indices, np.arange(len(audio_data)), audio_data).astype(np.float32)

        return audio_data

    def extract_acoustic_embedding(self, audio_data: np.ndarray, original_sr: int = 16000) -> Tuple[np.ndarray, bool]:
        """Extracts a 128-dimensional acoustic embedding from raw audio data.

        Returns (embedding_vector, is_valid).
        """
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        if audio_data is None or len(audio_data) == 0:
            return vec, False

        try:
            mono_16k = self.resample_to_16k_mono(audio_data, original_sr)
            if len(mono_16k) < 160:  # Less than 10ms
                return vec, False

            mfcc = compute_mfcc(mono_16k, sample_rate=self.target_sample_rate, n_mfcc=self.n_mfcc)
            # mfcc shape: (n_mfcc, num_frames)
            # Compute mean and standard deviation across frames
            mean_mfcc = np.mean(mfcc, axis=1)  # 40
            std_mfcc = np.std(mfcc, axis=1)    # 40

            # Slot 0-39: mean MFCCs
            vec[:40] = mean_mfcc
            # Slot 40-79: std MFCCs
            vec[40:80] = std_mfcc

            # Acoustic energy & dynamics
            energy = np.sum(mono_16k ** 2) / len(mono_16k)
            zcr = float(np.sum(np.abs(np.diff(np.sign(mono_16k)))) / (2.0 * len(mono_16k)))
            vec[80] = float(energy)
            vec[81] = float(zcr)

            # Normalize embedding
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm

            return vec, True
        except Exception as e:
            logger.error(f"Error computing acoustic embedding: {e}")
            return vec, False
