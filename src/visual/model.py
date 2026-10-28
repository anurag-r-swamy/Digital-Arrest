"""Composite visual branch boundary."""

from typing import Any

import numpy as np

from src.utils.interfaces import BranchOutput


class VisualBranch:
    """Aggregate visual forensic and victim-state submodules."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.embedding_dim = int(self.config.get("embedding_dim", 128))

    def infer(self, chunk: Any) -> BranchOutput:
        """Return a visual risk score and explainable submodule labels."""
        del chunk
        # TODO: run face, deepfake, background, document, and FER submodules.
        return BranchOutput(0.0, np.zeros(self.embedding_dim, dtype=np.float32), {}, "Visual models are not trained.")
