"""Datasets for stress and spoof acoustic training."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.acoustic.features import extract_features

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

    class Dataset:  # type: ignore[no-redef]
        """Fallback Dataset base when torch is unavailable."""

        pass


RAVDESS_STRESS_CODES = {"04", "05", "06", "07", "08"}  # sad/angry/fear/disgust/surprise
CREMAD_STRESS_CODES = {"ANG", "DIS", "FEA", "SAD"}
SPOOF_HINTS = ("spoof", "fake", "synth", "wavefake")
BONAFIDE_HINTS = ("bonafide", "real", "genuine")


@dataclass(frozen=True)
class AcousticSample:
    """Manifest sample with dual-task labels and masks."""

    audio_path: Path
    stress_label: float
    stress_mask: float
    spoof_label: float
    spoof_mask: float
    source: str


class AcousticDataset(Dataset):
    """Feature-ready dataset for RAVDESS/CREMA-D and ASVspoof/WaveFake."""

    def __init__(
        self,
        manifest_path: str | Path,
        sample_rate: int = 16000,
        window_seconds: float = 4.0,
        n_mels: int = 64,
        n_mfcc: int = 13,
        augment: bool = False,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for AcousticDataset.")
        self.manifest_path = Path(manifest_path)
        self.sample_rate = sample_rate
        self.window_seconds = window_seconds
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.augment = augment
        self.samples = self._load_manifest(self.manifest_path)
        self.window_samples = int(round(window_seconds * sample_rate))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        try:
            import librosa
        except ImportError as exc:
            raise RuntimeError("librosa is required for acoustic dataset loading.") from exc

        sample = self.samples[index]
        audio, _ = librosa.load(str(sample.audio_path), sr=self.sample_rate, mono=True)
        audio = _fix_audio_length(audio.astype(np.float32), self.window_samples)
        if self.augment:
            audio = augment_audio(audio)
        features = extract_features(
            audio=audio,
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
            n_mfcc=self.n_mfcc,
        )
        return {
            "features": torch.from_numpy(features),
            "stress_label": torch.tensor(sample.stress_label, dtype=torch.float32),
            "stress_mask": torch.tensor(sample.stress_mask, dtype=torch.float32),
            "spoof_label": torch.tensor(sample.spoof_label, dtype=torch.float32),
            "spoof_mask": torch.tensor(sample.spoof_mask, dtype=torch.float32),
        }

    @staticmethod
    def _load_manifest(path: Path) -> list[AcousticSample]:
        if not path.exists():
            raise FileNotFoundError(f"Acoustic manifest not found: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"audio_path", "source", "stress_label", "stress_mask", "spoof_label", "spoof_mask"}
            if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                raise ValueError(
                    "Manifest must contain: audio_path,source,stress_label,stress_mask,spoof_label,spoof_mask"
                )
            out: list[AcousticSample] = []
            for row in reader:
                audio_path = Path(str(row["audio_path"]))
                if not audio_path.exists():
                    continue
                out.append(
                    AcousticSample(
                        audio_path=audio_path,
                        source=str(row["source"]),
                        stress_label=float(row["stress_label"]),
                        stress_mask=float(row["stress_mask"]),
                        spoof_label=float(row["spoof_label"]),
                        spoof_mask=float(row["spoof_mask"]),
                    )
                )
            if not out:
                raise ValueError(f"No valid samples found in {path}")
            return out


def build_manifest(
    output_path: str | Path,
    ravdess_root: str | Path | None = None,
    cremad_root: str | Path | None = None,
    asvspoof_root: str | Path | None = None,
    wavefake_root: str | Path | None = None,
) -> Path:
    """Create CSV manifest by scanning known dataset roots."""
    rows: list[dict[str, str]] = []
    if ravdess_root:
        rows.extend(_scan_ravdess(Path(ravdess_root)))
    if cremad_root:
        rows.extend(_scan_cremad(Path(cremad_root)))
    if asvspoof_root:
        rows.extend(_scan_spoof(Path(asvspoof_root), "asvspoof"))
    if wavefake_root:
        rows.extend(_scan_spoof(Path(wavefake_root), "wavefake"))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["audio_path", "source", "stress_label", "stress_mask", "spoof_label", "spoof_mask"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return output


def augment_audio(audio: np.ndarray, noise_std: float = 0.003, max_shift_ratio: float = 0.1) -> np.ndarray:
    """Add light Gaussian noise and circular time shift."""
    shifted = np.asarray(audio, dtype=np.float32).copy()
    max_shift = int(max_shift_ratio * shifted.size)
    if max_shift > 0:
        shift = int(np.random.randint(-max_shift, max_shift + 1))
        shifted = np.roll(shifted, shift)
    noise = np.random.normal(loc=0.0, scale=noise_std, size=shifted.shape).astype(np.float32)
    return shifted + noise


def _scan_ravdess(root: Path) -> list[dict[str, str]]:
    if not root.exists():
        return []
    rows: list[dict[str, str]] = []
    for wav in root.rglob("*.wav"):
        parts = wav.stem.split("-")
        if len(parts) < 3:
            continue
        emotion = parts[2]
        stress = "1" if emotion in RAVDESS_STRESS_CODES else "0"
        rows.append(
            {
                "audio_path": str(wav.resolve()),
                "source": "ravdess",
                "stress_label": stress,
                "stress_mask": "1",
                "spoof_label": "0",
                "spoof_mask": "0",
            }
        )
    return rows


def _scan_cremad(root: Path) -> list[dict[str, str]]:
    if not root.exists():
        return []
    rows: list[dict[str, str]] = []
    for wav in root.rglob("*.wav"):
        parts = wav.stem.split("_")
        if len(parts) < 3:
            continue
        emotion = parts[2]
        stress = "1" if emotion in CREMAD_STRESS_CODES else "0"
        rows.append(
            {
                "audio_path": str(wav.resolve()),
                "source": "crema-d",
                "stress_label": stress,
                "stress_mask": "1",
                "spoof_label": "0",
                "spoof_mask": "0",
            }
        )
    return rows


def _scan_spoof(root: Path, source: str) -> list[dict[str, str]]:
    if not root.exists():
        return []
    rows: list[dict[str, str]] = []
    for wav in root.rglob("*.wav"):
        name = wav.stem.casefold()
        if any(token in name for token in BONAFIDE_HINTS):
            spoof = "0"
        elif any(token in name for token in SPOOF_HINTS):
            spoof = "1"
        else:
            continue
        rows.append(
            {
                "audio_path": str(wav.resolve()),
                "source": source,
                "stress_label": "0",
                "stress_mask": "0",
                "spoof_label": spoof,
                "spoof_mask": "1",
            }
        )
    return rows


def _fix_audio_length(audio: np.ndarray, target_samples: int) -> np.ndarray:
    if audio.size == target_samples:
        return audio
    if audio.size > target_samples:
        return audio[:target_samples]
    out = np.zeros(target_samples, dtype=np.float32)
    out[: audio.size] = audio
    return out
