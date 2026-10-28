"""Deepfake and lip-sync inference returning BranchOutput."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - runtime guard
    torch = None  # type: ignore[assignment]

from src.utils.interfaces import BranchOutput
from src.visual.deepfake.model import TemporalDeepfakeModel, compute_lip_sync_score


class DeepfakeBranch:
    """Local-checkpoint temporal deepfake branch."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for deepfake inference.")
        self.config = config or {}
        self.frame_count = int(self.config.get("frame_count", 16))
        self.frame_size = int(self.config.get("frame_size", 224))
        self.embedding_dim = int(self.config.get("embedding_dim", 128))
        self.device = _resolve_device(str(self.config.get("device", "auto")))
        self.model = TemporalDeepfakeModel(
            embedding_dim=self.embedding_dim,
            transformer_heads=int(self.config.get("transformer_heads", 4)),
            transformer_layers=int(self.config.get("transformer_layers", 2)),
            pretrained=False,
        ).to(self.device).eval()
        self._ready = False
        model_path = str(self.config.get("model_path", "")).strip()
        if model_path:
            checkpoint = Path(model_path)
            if not checkpoint.exists():
                raise FileNotFoundError(f"Deepfake checkpoint not found: {checkpoint}")
            state = torch.load(checkpoint, map_location="cpu")
            self.model.load_state_dict(state.get("state_dict", state))
            self._ready = True

    def infer(
        self,
        frames: Any,
        audio: Any | None = None,
        landmarks: Any | None = None,
    ) -> BranchOutput:
        """Return deepfake risk, embedding, labels, and explanation."""
        if not self._ready:
            return BranchOutput(
                0.0,
                np.zeros(self.embedding_dim, dtype=np.float32),
                {},
                "Deepfake checkpoint unavailable (set visual.deepfake.model_path).",
            )
        frame_tensor = _preprocess_frames(frames, self.frame_count, self.frame_size)
        with torch.no_grad():
            fake_logit, embedding = self.model(frame_tensor.to(self.device))
            fake_probability = float(torch.sigmoid(fake_logit).item())
            vector = embedding.squeeze(0).cpu().numpy().astype(np.float32)

        sync_score = 0.0
        correlation = 0.0
        if audio is not None and landmarks is not None:
            result = compute_lip_sync_score(
                landmarks=landmarks,
                audio=np.asarray(audio, dtype=np.float32),
                sample_rate=int(self.config.get("sample_rate", 16000)),
                frame_rate=float(self.config.get("frame_rate", 5.0)),
            )
            sync_score = result.score
            correlation = result.correlation

        score = float(np.clip(0.75 * fake_probability + 0.25 * (1.0 - sync_score), 0.0, 1.0))
        labels = {
            "deepfake_probability": fake_probability,
            "lip_sync_score": sync_score,
            "lip_sync_correlation": correlation,
        }
        explanation = (
            f"Temporal deepfake probability={fake_probability:.2f}; "
            f"audio-visual lip-sync={sync_score:.2f}."
        )
        return BranchOutput(score=score, embedding=vector, labels=labels, explanation=explanation)


def infer(
    frames: Any,
    audio: Any | None = None,
    landmarks: Any | None = None,
    config: dict[str, Any] | None = None,
) -> BranchOutput:
    """Convenience deepfake inference entry point."""
    return DeepfakeBranch(config).infer(frames, audio=audio, landmarks=landmarks)


def _preprocess_frames(frames: Any, frame_count: int, frame_size: int) -> torch.Tensor:
    if torch is None:
        raise RuntimeError("PyTorch is required for frame preprocessing.")
    try:
        from PIL import Image
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError("Pillow and torchvision are required for deepfake inference.") from exc
    if isinstance(frames, torch.Tensor):
        tensor = frames.detach().float()
        if tensor.ndim == 5:
            return tensor
        if tensor.ndim == 4:
            return tensor.unsqueeze(0)
    images = list(frames)
    if not images:
        raise ValueError("At least one frame is required.")
    if len(images) < frame_count:
        images = images + [images[-1]] * (frame_count - len(images))
    else:
        indices = np.linspace(0, len(images) - 1, frame_count).round().astype(int)
        images = [images[index] for index in indices]
    pipeline = transforms.Compose(
        [
            transforms.Resize((frame_size, frame_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensors = []
    for frame in images:
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Each frame must have shape [height, width, 3].")
        tensors.append(pipeline(Image.fromarray(array.astype(np.uint8))))
    return torch.stack(tensors, dim=0).unsqueeze(0)


def _resolve_device(device: str) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required for device resolution.")
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
