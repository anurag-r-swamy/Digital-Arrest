"""Training entry point for temporal deepfake detection."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, Dataset, random_split
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - runtime guard
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    AdamW = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment]
    random_split = None  # type: ignore[assignment]
    SummaryWriter = None  # type: ignore[assignment]

import numpy as np

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.visual.deepfake.infer import _preprocess_frames
from src.visual.deepfake.model import TemporalDeepfakeModel


class FaceSequenceDataset(Dataset):
    """Load FaceForensics++/Celeb-DF frame sequences from a CSV manifest or root."""

    def __init__(
        self,
        root: str | Path | None = None,
        manifest_path: str | Path | None = None,
        frame_count: int = 16,
        frame_size: int = 224,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for FaceSequenceDataset.")
        self.frame_count = frame_count
        self.frame_size = frame_size
        self.samples = self._read_samples(root, manifest_path)
        if not self.samples:
            raise ValueError("No frame sequences found.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_dir, label = self.samples[index]
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required for frame sequence loading.") from exc
        frame_paths = sorted(
            [*sequence_dir.glob("*.jpg"), *sequence_dir.glob("*.jpeg"), *sequence_dir.glob("*.png")]
        )
        if not frame_paths:
            raise ValueError(f"No image frames found in {sequence_dir}")
        frames = [np.asarray(Image.open(path).convert("RGB")) for path in frame_paths]
        tensor = _preprocess_frames(frames, self.frame_count, self.frame_size).squeeze(0)
        return tensor, torch.tensor(label, dtype=torch.float32)

    @staticmethod
    def _read_samples(
        root: str | Path | None,
        manifest_path: str | Path | None,
    ) -> list[tuple[Path, int]]:
        samples: list[tuple[Path, int]] = []
        if manifest_path:
            path = Path(manifest_path)
            if not path.exists():
                raise FileNotFoundError(f"Deepfake manifest not found: {path}")
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames or not {"sequence_dir", "label"}.issubset(reader.fieldnames):
                    raise ValueError("Deepfake manifest requires sequence_dir and label columns.")
                for row in reader:
                    sequence = Path(row["sequence_dir"])
                    if sequence.exists():
                        samples.append((sequence, int(row["label"])))
            return samples
        if root is None:
            return samples
        root_path = Path(root)
        real_names = {"real", "original", "youtube", "pristine", "real_faces"}
        fake_names = {"fake", "manipulated", "deepfakes", "faceswap", "celeb-df"}
        for label_name, label in ((real_names, 0), (fake_names, 1)):
            for class_dir in sorted(path for path in root_path.rglob("*") if path.is_dir() and path.name.casefold() in label_name):
                direct_frames = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.png"))
                if direct_frames:
                    samples.append((class_dir, label))
                    continue
                for sequence_dir in sorted(path for path in class_dir.iterdir() if path.is_dir()):
                    if any(sequence_dir.glob(extension) for extension in ("*.jpg", "*.jpeg", "*.png")):
                        samples.append((sequence_dir, label))
        return samples


def train(config_path: str) -> None:
    """Train EfficientNet-B0 plus temporal Transformer on local frame sequences."""
    _require_dependencies()
    config = load_config(config_path)
    settings = config.get("deepfake", {})
    train_cfg = settings.get("train", {})
    set_seed(int(train_cfg.get("seed", 42)))
    dataset = FaceSequenceDataset(
        root=train_cfg.get("data_root") or None,
        manifest_path=train_cfg.get("manifest_path") or None,
        frame_count=int(settings.get("frame_count", 16)),
        frame_size=int(settings.get("frame_size", 224)),
    )
    val_size = max(1, int(len(dataset) * float(train_cfg.get("val_split", 0.2))))
    train_size = max(1, len(dataset) - val_size)
    if train_size + val_size > len(dataset):
        train_size = len(dataset) - val_size
    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(int(train_cfg.get("seed", 42))),
    )
    loader_args = {
        "batch_size": int(train_cfg.get("batch_size", 2)),
        "num_workers": int(train_cfg.get("num_workers", 0)),
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    device = _resolve_device(str(train_cfg.get("device", "auto")))
    model = TemporalDeepfakeModel(
        embedding_dim=int(settings.get("embedding_dim", 128)),
        transformer_heads=int(settings.get("transformer_heads", 4)),
        transformer_layers=2,
        pretrained=bool(train_cfg.get("pretrained", True)),
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=float(train_cfg.get("learning_rate", 1e-4)))
    writer = SummaryWriter(log_dir=str(train_cfg.get("tensorboard_dir", "reports/tensorboard/deepfake")))
    output_dir = Path(str(train_cfg.get("output_dir", "checkpoints/deepfake")))
    output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    for epoch in range(int(train_cfg.get("epochs", 10))):
        train_loss = _run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss = _run_epoch(model, val_loader, criterion, optimizer, device, False)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({"state_dict": model.state_dict(), "config": config}, output_dir / "best.pt")
    writer.close()


def _run_epoch(model: Any, loader: Any, criterion: Any, optimizer: Any, device: Any, training: bool) -> float:
    model.train(training)
    total = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for frames, labels in loader:
            logits, _ = model(frames.to(device))
            loss = criterion(logits, labels.to(device))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += float(loss.item())
    return total / max(1, len(loader))


def _resolve_device(name: str) -> Any:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _require_dependencies() -> None:
    if torch is None or AdamW is None or DataLoader is None or random_split is None or SummaryWriter is None:
        raise RuntimeError("Deepfake training requires PyTorch and TensorBoard.")
