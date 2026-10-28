"""FER2013 training entry point."""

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

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.visual.fer.model import FERClassifier, FER2013_LABELS


class FER2013Dataset(Dataset):
    """Read the standard FER2013 CSV with emotion and pixel columns."""

    def __init__(self, csv_path: str | Path) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for FER2013Dataset.")
        self.rows: list[tuple[int, list[float]]] = []
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"FER2013 CSV not found: {path}")
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"emotion", "pixels"}.issubset(reader.fieldnames):
                raise ValueError("FER2013 CSV must contain emotion and pixels columns.")
            for row in reader:
                emotion = int(row["emotion"])
                pixels = [float(value) / 255.0 for value in row["pixels"].split()]
                if emotion not in range(len(FER2013_LABELS)) or len(pixels) != 48 * 48:
                    continue
                self.rows.append((emotion, pixels))
        if not self.rows:
            raise ValueError(f"No valid FER2013 rows found in {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        label, pixels = self.rows[index]
        gray = torch.tensor(pixels, dtype=torch.float32).reshape(1, 48, 48)
        image = gray.repeat(3, 1, 1)
        image = torch.nn.functional.interpolate(
            image.unsqueeze(0),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        image = (image - 0.485) / 0.229
        return image, torch.tensor(label, dtype=torch.long)


def train(config_path: str) -> None:
    """Fine-tune a local ResNet18 FER classifier."""
    _require_dependencies()
    config = load_config(config_path)
    train_cfg = config.get("fer", {}).get("train", {})
    csv_path = str(train_cfg.get("csv_path", "data/processed/fer2013.csv"))
    dataset = FER2013Dataset(csv_path)
    set_seed(int(train_cfg.get("seed", 42)))
    val_fraction = float(train_cfg.get("val_split", 0.2))
    val_size = max(1, int(len(dataset) * val_fraction))
    train_size = max(1, len(dataset) - val_size)
    if train_size + val_size > len(dataset):
        train_size = len(dataset) - val_size
    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(int(train_cfg.get("seed", 42))),
    )
    train_loader = DataLoader(train_set, batch_size=int(train_cfg.get("batch_size", 64)), shuffle=True)
    val_loader = DataLoader(val_set, batch_size=int(train_cfg.get("batch_size", 64)), shuffle=False)

    device = _resolve_device(str(train_cfg.get("device", "auto")))
    model = FERClassifier(
        pretrained=bool(train_cfg.get("pretrained", False)),
        embedding_dim=int(train_cfg.get("embedding_dim", 128)),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=float(train_cfg.get("learning_rate", 1e-4)))
    writer = SummaryWriter(log_dir=str(train_cfg.get("tensorboard_dir", "reports/tensorboard/fer")))
    output_dir = Path(str(train_cfg.get("output_dir", "checkpoints/fer")))
    output_dir.mkdir(parents=True, exist_ok=True)

    best_accuracy = -1.0
    patience = int(train_cfg.get("patience", 3))
    stale_epochs = 0
    for epoch in range(int(train_cfg.get("epochs", 10))):
        train_loss = _run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_accuracy = _evaluate(model, val_loader, criterion, device)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("accuracy/val", val_accuracy, epoch)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            stale_epochs = 0
            torch.save({"state_dict": model.state_dict(), "labels": FER2013_LABELS}, output_dir / "best.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    writer.close()


def _run_epoch(model: Any, loader: Any, criterion: Any, optimizer: Any, device: Any, training: bool) -> float:
    model.train(training)
    total = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += float(loss.item())
    return total / max(1, len(loader))


def _evaluate(model: Any, loader: Any, criterion: Any, device: Any) -> tuple[float, float]:
    model.eval()
    total, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            logits, _ = model(images.to(device))
            labels = labels.to(device)
            total += float(criterion(logits, labels).item())
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            count += int(labels.numel())
    return total / max(1, len(loader)), correct / max(1, count)


def _resolve_device(name: str) -> Any:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _require_dependencies() -> None:
    if torch is None or AdamW is None or DataLoader is None or random_split is None or SummaryWriter is None:
        raise RuntimeError("FER training requires PyTorch and TensorBoard.")
