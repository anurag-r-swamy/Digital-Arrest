"""Acoustic feature extraction with librosa."""

from typing import Any

import numpy as np


def extract_features(
    audio: np.ndarray,
    sample_rate: int = 16000,
    n_mels: int = 64,
    n_mfcc: int = 13,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    """Return [channels, n_mels, time] using log-mel, MFCC, pitch, energy, speaking-rate."""
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("librosa is required for acoustic feature extraction.") from exc

    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        raise ValueError("Audio chunk cannot be empty.")

    mel = librosa.feature.melspectrogram(
        y=mono,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

    mfcc = librosa.feature.mfcc(
        y=mono,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    ).astype(np.float32)
    mfcc_resized = _resize_rows(mfcc, n_mels)

    f0, _, _ = librosa.pyin(
        mono,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sample_rate,
        frame_length=n_fft,
        hop_length=hop_length,
    )
    f0 = np.nan_to_num(f0, nan=0.0).astype(np.float32)
    frame_count = log_mel.shape[1]
    f0 = _resize_vector(f0, frame_count)
    pitch_map = np.tile(f0[None, :], (n_mels, 1))

    rms = librosa.feature.rms(y=mono, frame_length=n_fft, hop_length=hop_length).squeeze(0).astype(np.float32)
    rms = _resize_vector(rms, frame_count)
    energy_map = np.tile(rms[None, :], (n_mels, 1))

    speaking_rate = _estimate_speaking_rate(mono, sample_rate)
    speaking_rate_map = np.full((n_mels, frame_count), speaking_rate, dtype=np.float32)

    return np.stack(
        [log_mel, mfcc_resized, pitch_map, energy_map, speaking_rate_map],
        axis=0,
    ).astype(np.float32)


def describe_chunk(chunk: Any) -> dict[str, float]:
    """Return lightweight diagnostics useful before model inference."""
    values = np.asarray(chunk, dtype=np.float32)
    return {
        "duration_samples": float(values.size),
        "duration_seconds": float(values.size / 16000.0),
        "energy": float(np.mean(values**2)),
    }


def _resize_rows(matrix: np.ndarray, target_rows: int) -> np.ndarray:
    if matrix.shape[0] == target_rows:
        return matrix
    x_old = np.linspace(0.0, 1.0, matrix.shape[0], dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_rows, dtype=np.float32)
    out = np.vstack([np.interp(x_new, x_old, matrix[:, col]) for col in range(matrix.shape[1])]).T
    return out.astype(np.float32)


def _resize_vector(vector: np.ndarray, target_len: int) -> np.ndarray:
    if vector.size == target_len:
        return vector.astype(np.float32)
    if vector.size <= 1:
        return np.zeros(target_len, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, vector.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    return np.interp(x_new, x_old, vector).astype(np.float32)


def _estimate_speaking_rate(audio: np.ndarray, sample_rate: int) -> float:
    """Estimate syllable-like event rate using onset peaks."""
    try:
        import librosa
    except ImportError:
        return 0.0
    onset_env = librosa.onset.onset_strength(y=audio, sr=sample_rate)
    peaks = librosa.util.peak_pick(
        onset_env,
        pre_max=3,
        post_max=3,
        pre_avg=3,
        post_avg=5,
        delta=0.2,
        wait=3,
    )
    duration = max(1e-6, audio.size / float(sample_rate))
    return float(len(peaks) / duration)
