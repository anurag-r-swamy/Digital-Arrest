"""Fusion training on simulated multimodal call outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.utils.data import DataLoader, TensorDataset
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    AdamW = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    TensorDataset = None  # type: ignore[assignment]
    SummaryWriter = None  # type: ignore[assignment]

from src.fusion.fusion_model import DEFAULT_BRANCHES, CrossModalAttentionFusion, LateFusionMLP
from src.utils.config import load_config
from src.utils.seed import set_seed


def train(config_path: str) -> None:
    """Train selected fusion model from deterministic simulated call outputs."""
    if any(item is None for item in (torch, nn, AdamW, DataLoader, TensorDataset, SummaryWriter)):
        raise RuntimeError("Fusion training requires PyTorch and TensorBoard.")
    config = load_config(config_path)
    set_seed(int(config.get("seed", 42)))
    branch_names = tuple(config.get("enabled_branches", DEFAULT_BRANCHES))
    embedding_dim = int(config.get("embedding_dim", 128))
    hidden_dim = int(config.get("hidden_dim", 128))
    mode = str(config.get("mode", "late"))
    samples = int(config.get("train_samples", 512))
    embeddings, scores, masks, targets = simulate_call_outputs(samples, branch_names, embedding_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cls = LateFusionMLP if mode == "late" else CrossModalAttentionFusion
    model = model_cls(branch_names, embedding_dim, hidden_dim).to(device)
    dataset = TensorDataset(
        torch.from_numpy(embeddings),
        torch.from_numpy(scores),
        torch.from_numpy(masks),
        torch.from_numpy(targets),
    )
    loader = DataLoader(dataset, batch_size=int(config.get("batch_size", 32)), shuffle=True)
    optimizer = AdamW(model.parameters(), lr=float(config.get("learning_rate", 1e-3)))
    criterion = nn.BCEWithLogitsLoss()
    writer = SummaryWriter(log_dir=str(config.get("tensorboard_dir", "reports/tensorboard/fusion")))
    output = Path(str(config.get("model_path", "checkpoints/fusion/best.pt")))
    output.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    for epoch in range(int(config.get("epochs", 20))):
        model.train()
        total = 0.0
        for batch_embeddings, batch_scores, batch_masks, batch_targets in loader:
            logits = model(
                batch_embeddings.to(device),
                batch_scores.to(device),
                batch_masks.to(device),
            )
            loss = criterion(logits, batch_targets.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        mean_loss = total / max(1, len(loader))
        writer.add_scalar("loss/train", mean_loss, epoch)
        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "mode": mode,
                    "branch_names": branch_names,
                    "embedding_dim": embedding_dim,
                    "hidden_dim": hidden_dim,
                },
                output,
            )
    writer.close()


def simulate_call_outputs(
    samples: int,
    branch_names: tuple[str, ...] = DEFAULT_BRANCHES,
    embedding_dim: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic branch outputs with missing branches and labels."""
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(size=(samples, len(branch_names), embedding_dim)).astype(np.float32)
    scores = rng.uniform(0.0, 1.0, size=(samples, len(branch_names))).astype(np.float32)
    masks = (rng.uniform(size=(samples, len(branch_names))) > 0.12).astype(np.float32)
    evidence = (scores * masks).sum(axis=1) / np.maximum(masks.sum(axis=1), 1.0)
    targets = (evidence + 0.1 * rng.normal(size=samples) > 0.55).astype(np.float32)
    return embeddings, scores, masks, targets
