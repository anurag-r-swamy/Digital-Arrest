"""Training entry point for semantic multi-label classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import f1_score, roc_auc_score
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, random_split
    from torch.utils.tensorboard import SummaryWriter
    from tqdm import tqdm
except ImportError:  # pragma: no cover - runtime guard
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    f1_score = None  # type: ignore[assignment]
    roc_auc_score = None  # type: ignore[assignment]
    AdamW = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    random_split = None  # type: ignore[assignment]
    SummaryWriter = None  # type: ignore[assignment]
    tqdm = None  # type: ignore[assignment]

from src.semantic.dataset import LABEL_COLUMNS, SemanticDataset
from src.semantic.model import SemanticClassifier, build_artifacts
from src.utils.config import load_config
from src.utils.seed import set_seed


@dataclass
class TrainingConfig:
    """Typed semantic training settings."""

    train_csv: str
    model_name: str = "xlm-roberta-base"
    output_dir: str = "checkpoints/semantic"
    max_length: int = 128
    batch_size: int = 8
    learning_rate: float = 2e-5
    epochs: int = 5
    val_split: float = 0.2
    patience: int = 2
    seed: int = 42
    device: str = "auto"
    num_workers: int = 0
    weight_decay: float = 0.01
    dropout: float = 0.2
    class_weight_power: float = 1.0
    tensorboard_dir: str = "reports/tensorboard/semantic"


def train(config_path: str) -> None:
    """Fine-tune multilingual transformer with early stopping."""
    if any(item is None for item in (np, torch, nn, f1_score, roc_auc_score, AdamW, DataLoader, random_split, SummaryWriter, tqdm)):
        raise RuntimeError("Training requires numpy, torch, scikit-learn, tensorboard, and tqdm.")
    config = load_config(config_path)
    train_cfg = _parse_training_config(config)
    set_seed(train_cfg.seed)
    device = _resolve_device(train_cfg.device)

    artifacts = build_artifacts(
        {
            "model_name": train_cfg.model_name,
            "dropout": train_cfg.dropout,
            "local_model_path": config.get("local_model_path", ""),
        },
        for_inference=False,
    )
    model: SemanticClassifier = artifacts.model.to(device)

    dataset = SemanticDataset(
        csv_path=train_cfg.train_csv,
        tokenizer=artifacts.tokenizer,
        max_length=train_cfg.max_length,
    )
    train_dataset, val_dataset = _split_dataset(dataset, train_cfg.val_split, train_cfg.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=train_cfg.num_workers,
    )

    pos_weight = _compute_pos_weight(dataset, train_cfg.class_weight_power).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)

    output_dir = Path(train_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=train_cfg.tensorboard_dir)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(train_cfg.epochs):
        train_loss = _run_epoch(model, train_loader, criterion, optimizer, device=device, train_mode=True)
        val_loss, val_stats = _run_validation(model, val_loader, criterion, device=device)

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        for label, score in val_stats["f1"].items():
            writer.add_scalar(f"f1/{label}", score, epoch)
        for label, score in val_stats["auc"].items():
            writer.add_scalar(f"auc/{label}", score, epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = model.state_dict()
            torch.save(
                {
                    "state_dict": best_state,
                    "model_name": train_cfg.model_name,
                    "label_names": list(LABEL_COLUMNS),
                    "max_length": train_cfg.max_length,
                },
                output_dir / "best.pt",
            )
            artifacts.tokenizer.save_pretrained(output_dir)
        else:
            patience_counter += 1
            if patience_counter >= train_cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    writer.close()


def _parse_training_config(config: dict[str, Any]) -> TrainingConfig:
    train_section = config.get("train", {})
    if "train_csv" not in train_section:
        raise ValueError("semantic config must define train.train_csv")
    return TrainingConfig(
        train_csv=str(train_section["train_csv"]),
        model_name=str(config.get("model_name", "xlm-roberta-base")),
        output_dir=str(train_section.get("output_dir", "checkpoints/semantic")),
        max_length=int(train_section.get("max_length", 128)),
        batch_size=int(train_section.get("batch_size", 8)),
        learning_rate=float(train_section.get("learning_rate", 2e-5)),
        epochs=int(train_section.get("epochs", 5)),
        val_split=float(train_section.get("val_split", 0.2)),
        patience=int(train_section.get("patience", 2)),
        seed=int(train_section.get("seed", 42)),
        device=str(train_section.get("device", "auto")),
        num_workers=int(train_section.get("num_workers", 0)),
        weight_decay=float(train_section.get("weight_decay", 0.01)),
        dropout=float(config.get("dropout", 0.2)),
        class_weight_power=float(train_section.get("class_weight_power", 1.0)),
        tensorboard_dir=str(train_section.get("tensorboard_dir", "reports/tensorboard/semantic")),
    )


def _split_dataset(dataset: SemanticDataset, val_split: float, seed: int) -> tuple[Any, Any]:
    if len(dataset) < 2:
        raise ValueError("Semantic training requires at least 2 samples for train/validation split.")
    val_size = max(1, int(len(dataset) * val_split))
    train_size = max(1, len(dataset) - val_size)
    if train_size + val_size != len(dataset):
        val_size = len(dataset) - train_size
    return random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed))


def _compute_pos_weight(dataset: SemanticDataset, power: float) -> torch.Tensor:
    labels = dataset.label_matrix()
    positives = labels.sum(dim=0)
    negatives = labels.shape[0] - positives
    weight = (negatives / (positives + 1e-6)).pow(power)
    return torch.clamp(weight, min=1.0, max=20.0).float()


def _run_epoch(
    model: SemanticClassifier,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train_mode: bool,
) -> float:
    if train_mode:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for batch in tqdm(loader, disable=True):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits, _ = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            if train_mode and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item())
    return total_loss / max(1, len(loader))


def _run_validation(
    model: SemanticClassifier,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, dict[str, float]]]:
    val_loss = _run_epoch(model, loader, criterion, optimizer=None, device=device, train_mode=False)

    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits, _ = model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    if not all_logits:
        empty = {label: float("nan") for label in LABEL_COLUMNS}
        return val_loss, {"f1": empty, "auc": empty}

    logits = torch.cat(all_logits, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype("int32")

    f1: dict[str, float] = {}
    auc: dict[str, float] = {}
    for idx, name in enumerate(LABEL_COLUMNS):
        f1[name] = float(f1_score(labels[:, idx], preds[:, idx], zero_division=0))
        try:
            auc[name] = float(roc_auc_score(labels[:, idx], probs[:, idx]))
        except ValueError:
            auc[name] = float("nan")
    return val_loss, {"f1": f1, "auc": auc}


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
