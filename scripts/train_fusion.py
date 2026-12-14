"""Training script for VidArrestNet Multimodal Fusion Classifier."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vidarrestnet.config import FusionConfig, default_config
from vidarrestnet.dataset.loaders import MultimodalDataset
from vidarrestnet.dataset.manifest import ManifestManager
from vidarrestnet.dataset.splits import split_dataset
from vidarrestnet.models.checkpoint import CheckpointManager
from vidarrestnet.models.fusion import MultimodalFusionNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_fusion")


def train(
    manifest_path: str,
    output_dir: str = "data/models/checkpoints",
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> None:
    manifest_p = Path(manifest_path)
    if not manifest_p.exists():
        logger.error(
            f"Dataset manifest does not exist at '{manifest_path}'. "
            f"VidArrestNet does not automatically download datasets. "
            f"Please supply your labeled dataset manifest and media files."
        )
        return

    report = ManifestManager.validate_manifest(manifest_p)
    if not report.is_valid:
        logger.error(f"Manifest validation failed with {len(report.errors)} errors: {report.errors}")
        return

    samples = ManifestManager.load_manifest(manifest_p)
    if len(samples) < 4:
        logger.error("Dataset has fewer than 4 samples. Insufficient data to train.")
        return

    train_samples, val_samples, _ = split_dataset(samples, seed=seed)
    train_dataset = MultimodalDataset(train_samples, base_dir=manifest_p.parent)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    model = MultimodalFusionNet(default_config.fusion).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for v, a, s, m, labels in train_loader:
            v, a, s, m, labels = v.to(device), a.to(device), s.to(device), m.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(v, a, s, m)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        logger.info(f"Epoch [{epoch}/{epochs}] - Loss: {avg_loss:.4f}")

    out_p = Path(output_dir) / "fusion_checkpoint.pt"
    CheckpointManager.save_checkpoint(
        model=model,
        save_path=out_p,
        epoch=epochs,
        metrics={"final_train_loss": avg_loss},
        config=default_config.fusion,
        notes="Trained multimodal fusion model checkpoint",
    )
    logger.info(f"Model saved to {out_p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VidArrestNet Multimodal Fusion Model")
    parser.add_argument("--manifest", type=str, required=True, help="Path to dataset manifest.json")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    args = parser.parse_args()

    train(manifest_path=args.manifest, epochs=args.epochs, batch_size=args.batch_size)
