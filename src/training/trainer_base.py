"""Base training coordinator with checkpointing, progress reporting, and interrupt handling."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.evaluator import ModelEvaluationReport, ModelEvaluator

logger = logging.getLogger("training.base")


class TrainerBase:
    """Manages epoch execution, loss computation, checkpoint saving, and metrics logging."""

    def __init__(
        self,
        model: nn.Module,
        output_dir: Path,
        device: Optional[torch.device] = None,
        progress_callback: Optional[Callable[[int, int, float, float, str], None]] = None,
    ):
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.progress_callback = progress_callback
        self.is_interrupted = False

    def interrupt(self) -> None:
        self.is_interrupted = True

    def train_loop(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> Dict[str, Any]:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        best_val_loss = float("inf")
        history: List[Dict[str, float]] = []
        start_time = time.time()

        for epoch in range(1, epochs + 1):
            if self.is_interrupted:
                logger.info("Training interrupted by user.")
                break

            # 1. Training Phase
            self.model.train()
            total_train_loss = 0.0
            num_train_batches = 0

            for batch in train_loader:
                if self.is_interrupted:
                    break
                inputs, labels = batch[0].to(self.device), batch[-1].to(self.device)
                optimizer.zero_grad()
                outputs = self.model(inputs)
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item()
                num_train_batches += 1

            train_loss = total_train_loss / max(1, num_train_batches)

            # 2. Validation Phase
            self.model.eval()
            total_val_loss = 0.0
            num_val_batches = 0

            with torch.no_grad():
                for batch in val_loader:
                    inputs, labels = batch[0].to(self.device), batch[-1].to(self.device)
                    outputs = self.model(inputs)
                    logits = outputs[0] if isinstance(outputs, tuple) else outputs
                    loss = criterion(logits, labels)
                    total_val_loss += loss.item()
                    num_val_batches += 1

            val_loss = total_val_loss / max(1, num_val_batches)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

            logger.info(f"Epoch [{epoch}/{epochs}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if self.progress_callback:
                status_msg = f"Epoch {epoch}/{epochs}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}"
                self.progress_callback(epoch, epochs, train_loss, val_loss, status_msg)

            # Checkpoint best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint("model_best.pt", epoch, {"val_loss": val_loss})

        # Save final model
        self.save_checkpoint("model.pt", epochs, {"final_val_loss": best_val_loss})
        total_time = time.time() - start_time

        return {
            "total_time_sec": total_time,
            "best_val_loss": best_val_loss,
            "history": history,
        }

    def save_checkpoint(self, filename: str, epoch: int, metrics: Dict[str, Any]) -> Path:
        save_path = self.output_dir / filename
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "metrics": metrics,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            save_path,
        )
        return save_path

    def evaluate_test_loader(self, test_loader: DataLoader, model_name: str) -> ModelEvaluationReport:
        self.model.eval()
        y_true: List[int] = []
        y_pred: List[int] = []
        all_probs: List[np.ndarray] = []
        latencies: List[float] = []

        with torch.no_grad():
            for batch in test_loader:
                inputs, labels = batch[0].to(self.device), batch[-1].to(self.device)
                t0 = time.time()
                outputs = self.model(inputs)
                latencies.append((time.time() - t0) * 1000.0)

                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                preds = np.argmax(probs, axis=1)

                y_true.extend(labels.cpu().numpy().tolist())
                y_pred.extend(preds.tolist())
                all_probs.append(probs)

        probs_arr = np.concatenate(all_probs, axis=0) if all_probs else None
        report = ModelEvaluator.evaluate(
            y_true=y_true,
            y_pred=y_pred,
            y_probs=probs_arr,
            latencies_ms=latencies,
            model_name=model_name,
        )

        # Save evaluation report metadata
        eval_path = self.output_dir / "evaluation.json"
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(asdict(report), f, indent=2)

        return report
