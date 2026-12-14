"""Model checkpoint management, saving, and corruption handling."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional
import torch

from vidarrestnet.config import FusionConfig

logger = logging.getLogger("vidarrestnet.models.checkpoint")


class CheckpointManager:
    """Safely saves and loads PyTorch model checkpoints with validation."""

    @staticmethod
    def save_checkpoint(
        model: torch.nn.Module,
        save_path: Path,
        epoch: int,
        metrics: Dict[str, float],
        config: Optional[FusionConfig] = None,
        notes: str = "",
    ) -> bool:
        """Saves a model checkpoint with training metadata."""
        try:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "metrics": metrics,
                "config": config.__dict__ if config else None,
                "notes": notes,
            }
            torch.save(payload, str(save_path))
            logger.info(f"Successfully saved checkpoint to {save_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save checkpoint to {save_path}: {e}")
            return False

    @staticmethod
    def load_checkpoint(load_path: Path, model: torch.nn.Module) -> Tuple[bool, Dict[str, Any]]:
        """Loads and validates a checkpoint file, handling missing or corrupt data gracefully."""
        load_path = Path(load_path)
        if not load_path.exists():
            logger.warning(f"Checkpoint file does not exist: {load_path}")
            return False, {"error": "File does not exist"}

        try:
            payload = torch.load(str(load_path), map_location="cpu")
            if not isinstance(payload, dict):
                return False, {"error": "Invalid checkpoint format: expected dictionary"}

            state_dict = payload.get("model_state_dict", payload)
            model.load_state_dict(state_dict)
            model.eval()
            logger.info(f"Loaded checkpoint from {load_path}")
            return True, payload
        except Exception as e:
            logger.error(f"Failed to load corrupt or incompatible checkpoint from {load_path}: {e}")
            return False, {"error": str(e)}
