"""Local scene classifier for lightweight background categorization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


SCENE_LABELS = ["police_station", "court", "office", "home"]


class SceneClassifier:
    """MobileNet scene classifier using a locally provisioned checkpoint."""

    def __init__(
        self,
        model_path: str = "",
        device: str = "auto",
        pretrained: bool = False,
    ) -> None:
        if torch is None or nn is None:
            raise RuntimeError("PyTorch is required for SceneClassifier.")
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError("timm is required for SceneClassifier.") from exc
        self.device = _resolve_device(device)
        self.model = timm.create_model("mobilenetv3_small_100", pretrained=pretrained, num_classes=len(SCENE_LABELS))
        self.model = self.model.to(self.device).eval()
        self._ready = False
        if model_path:
            path = Path(model_path)
            if not path.exists():
                raise FileNotFoundError(f"Scene checkpoint not found: {path}")
            state = torch.load(path, map_location="cpu")
            self.model.load_state_dict(state.get("state_dict", state))
            self._ready = True

    def predict(self, frame: object) -> tuple[str, dict[str, float]]:
        """Return scene label and probabilities from a local checkpoint."""
        if not self._ready:
            raise RuntimeError("Scene checkpoint is not loaded; set background.model_path.")
        tensor = _preprocess(frame).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()
        return SCENE_LABELS[int(np.argmax(probabilities))], {
            label: float(probabilities[index]) for index, label in enumerate(SCENE_LABELS)
        }


def _preprocess(frame: object) -> torch.Tensor:
    try:
        from PIL import Image
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError("Pillow and torchvision are required for scene inference.") from exc
    array = np.asarray(frame)
    image = Image.fromarray(array.astype(np.uint8))
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )(image)


def _resolve_device(name: str) -> Any:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
