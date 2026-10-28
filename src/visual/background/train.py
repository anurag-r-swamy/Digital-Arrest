"""Fine-tune the lightweight background scene classifier on a local ImageFolder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.visual.background.model import SCENE_LABELS, SceneClassifier


def train(
    data_root: str,
    output_path: str = "checkpoints/background/best.pt",
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    device: str = "auto",
    tensorboard_dir: str = "reports/tensorboard/background",
) -> None:
    """Fine-tune MobileNetV3 on local police/court/office/home folders."""
    try:
        import torch
        import torch.nn as nn
        from torch.optim import AdamW
        from torch.utils.data import DataLoader, random_split
        from torch.utils.tensorboard import SummaryWriter
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise RuntimeError("Background training requires PyTorch, torchvision, and TensorBoard.") from exc
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Scene dataset root not found: {root}")
    pipeline = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.ImageFolder(str(root), transform=pipeline)
    if dataset.classes != SCENE_LABELS:
        raise ValueError(f"Expected scene folders in order {SCENE_LABELS}; found {dataset.classes}")
    val_size = max(1, int(len(dataset) * 0.2))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    loaders = (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=batch_size, shuffle=False),
    )
    resolved = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    classifier = SceneClassifier(device=str(resolved), pretrained=True)
    model = classifier.model.to(resolved)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    writer = SummaryWriter(log_dir=tensorboard_dir)
    best_loss = float("inf")
    for epoch in range(epochs):
        train_loss = _run_epoch(model, loaders[0], criterion, optimizer, resolved, True)
        val_loss = _run_epoch(model, loaders[1], criterion, optimizer, resolved, False)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        if val_loss < best_loss:
            best_loss = val_loss
            destination = Path(output_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "labels": SCENE_LABELS}, destination)
    writer.close()


def _run_epoch(model: Any, loader: Any, criterion: Any, optimizer: Any, device: Any, training: bool) -> float:
    import torch

    model.train(training)
    context = torch.enable_grad() if training else torch.no_grad()
    total = 0.0
    with context:
        for images, labels in loader:
            logits = model(images.to(device))
            loss = criterion(logits, labels.to(device))
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += float(loss.item())
    return total / max(1, len(loader))
