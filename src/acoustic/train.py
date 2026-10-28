"""Training entry point for the acoustic branch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, random_split
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    accuracy_score = None  # type: ignore[assignment]
    f1_score = None  # type: ignore[assignment]
    precision_score = None  # type: ignore[assignment]
    recall_score = None  # type: ignore[assignment]
    AdamW = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    random_split = None  # type: ignore[assignment]
    SummaryWriter = None  # type: ignore[assignment]

from src.acoustic.dataset import AcousticDataset, build_manifest
from src.acoustic.model import AcousticCNN
from src.utils.config import load_config
from src.utils.seed import set_seed


@dataclass
class AcousticTrainConfig:
    manifest_path: str
    output_dir: str = "checkpoints/acoustic"
    batch_size: int = 16
    epochs: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_split: float = 0.2
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    tensorboard_dir: str = "reports/tensorboard/acoustic"
    augment: bool = True


def train(config_path: str) -> None:
    """Train the dual-head acoustic model with augmentation and TensorBoard."""
    _require_training_deps()
    config = load_config(config_path)
    train_cfg = _parse_config(config)
    set_seed(train_cfg.seed)
    device = _resolve_device(train_cfg.device)

    if not Path(train_cfg.manifest_path).exists():
        roots = config.get("dataset_roots", {})
        build_manifest(
            output_path=train_cfg.manifest_path,
            ravdess_root=roots.get("ravdess"),
            cremad_root=roots.get("cremad"),
            asvspoof_root=roots.get("asvspoof"),
            wavefake_root=roots.get("wavefake"),
        )

    dataset = AcousticDataset(
        manifest_path=train_cfg.manifest_path,
        sample_rate=int(config.get("sample_rate", 16000)),
        window_seconds=float(config.get("window_seconds", 4.0)),
        n_mels=int(config.get("n_mels", 64)),
        n_mfcc=int(config.get("n_mfcc", 13)),
        augment=train_cfg.augment,
    )
    train_set, val_set = _split_dataset(dataset, train_cfg.val_split, train_cfg.seed)
    train_loader = DataLoader(train_set, batch_size=train_cfg.batch_size, shuffle=True, num_workers=train_cfg.num_workers)
    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size, shuffle=False, num_workers=train_cfg.num_workers)

    model = AcousticCNN(in_channels=5, embedding_dim=int(config.get("embedding_dim", 128))).to(device)
    optimizer = AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    writer = SummaryWriter(log_dir=train_cfg.tensorboard_dir)
    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    for epoch in range(train_cfg.epochs):
        train_loss = _run_epoch(model, train_loader, optimizer, device, train_mode=True)
        val_loss = _run_epoch(model, val_loader, optimizer, device, train_mode=False)
        metrics = _evaluate(model, val_loader, device)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        for key, value in metrics.items():
            writer.add_scalar(f"metrics/{key}", value, epoch)

        if metrics["mean_f1"] > best_f1:
            best_f1 = metrics["mean_f1"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": config,
                },
                out_dir / "best.pt",
            )
    writer.close()


def _run_epoch(
    model: AcousticCNN,
    loader: Any,
    optimizer: Any,
    device: Any,
    train_mode: bool,
) -> float:
    model.train() if train_mode else model.eval()
    total = 0.0
    if train_mode:
        context = torch.enable_grad()
    else:
        context = torch.no_grad()
    with context:
        for batch in loader:
            x = batch["features"].to(device)
            stress_label = batch["stress_label"].to(device)
            stress_mask = batch["stress_mask"].to(device)
            spoof_label = batch["spoof_label"].to(device)
            spoof_mask = batch["spoof_mask"].to(device)

            stress_logit, spoof_logit, _ = model(x)
            stress_loss = _masked_bce(stress_logit, stress_label, stress_mask)
            spoof_loss = _masked_bce(spoof_logit, spoof_label, spoof_mask)
            loss = stress_loss + spoof_loss
            if train_mode:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += float(loss.item())
    return total / max(1, len(loader))


def _evaluate(model: AcousticCNN, loader: Any, device: Any) -> dict[str, float]:
    model.eval()
    stress_preds: list[int] = []
    stress_true: list[int] = []
    spoof_preds: list[int] = []
    spoof_true: list[int] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["features"].to(device)
            stress_label = batch["stress_label"].cpu().numpy()
            stress_mask = batch["stress_mask"].cpu().numpy()
            spoof_label = batch["spoof_label"].cpu().numpy()
            spoof_mask = batch["spoof_mask"].cpu().numpy()
            stress_logit, spoof_logit, _ = model(x)
            stress_prob = torch.sigmoid(stress_logit).cpu().numpy()
            spoof_prob = torch.sigmoid(spoof_logit).cpu().numpy()
            for i in range(len(stress_prob)):
                if stress_mask[i] > 0:
                    stress_preds.append(int(stress_prob[i] >= 0.5))
                    stress_true.append(int(stress_label[i]))
                if spoof_mask[i] > 0:
                    spoof_preds.append(int(spoof_prob[i] >= 0.5))
                    spoof_true.append(int(spoof_label[i]))

    metrics = {}
    metrics.update(_binary_metrics("stress", stress_true, stress_preds))
    metrics.update(_binary_metrics("spoof", spoof_true, spoof_preds))
    metrics["mean_f1"] = float(np.nanmean([metrics.get("stress_f1", np.nan), metrics.get("spoof_f1", np.nan)]))
    return metrics


def _binary_metrics(prefix: str, y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    if not y_true:
        return {
            f"{prefix}_accuracy": float("nan"),
            f"{prefix}_precision": float("nan"),
            f"{prefix}_recall": float("nan"),
            f"{prefix}_f1": float("nan"),
        }
    return {
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _masked_bce(logits: Any, target: Any, mask: Any) -> Any:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weighted = loss * mask
    denom = torch.clamp(mask.sum(), min=1.0)
    return weighted.sum() / denom


def _split_dataset(dataset: AcousticDataset, val_split: float, seed: int) -> tuple[Any, Any]:
    if len(dataset) < 2:
        raise ValueError("Need at least 2 samples for train/validation split.")
    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    if train_size <= 0:
        train_size = len(dataset) - 1
        val_size = 1
    return random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed))


def _parse_config(config: dict[str, Any]) -> AcousticTrainConfig:
    train_cfg = config.get("train", {})
    manifest = str(train_cfg.get("manifest_path", "data/processed/acoustic_manifest.csv"))
    return AcousticTrainConfig(
        manifest_path=manifest,
        output_dir=str(train_cfg.get("output_dir", "checkpoints/acoustic")),
        batch_size=int(train_cfg.get("batch_size", 16)),
        epochs=int(train_cfg.get("epochs", 8)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        val_split=float(train_cfg.get("val_split", 0.2)),
        seed=int(train_cfg.get("seed", 42)),
        num_workers=int(train_cfg.get("num_workers", 0)),
        device=str(train_cfg.get("device", "auto")),
        tensorboard_dir=str(train_cfg.get("tensorboard_dir", "reports/tensorboard/acoustic")),
        augment=bool(train_cfg.get("augment", True)),
    )


def _resolve_device(device: str) -> Any:
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _require_training_deps() -> None:
    required = [np, torch, F, accuracy_score, f1_score, precision_score, recall_score, AdamW, DataLoader, random_split, SummaryWriter]
    if any(item is None for item in required):
        raise RuntimeError("Acoustic training requires numpy, torch, scikit-learn, and tensorboard.")
