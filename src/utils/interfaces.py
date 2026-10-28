"""Shared typed contracts used by every modality branch."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

import numpy as np


@dataclass(frozen=True)
class BranchOutput:
    """Normalized output from one inference branch."""

    score: float
    embedding: np.ndarray
    labels: Mapping[str, Any] = field(default_factory=dict)
    explanation: str = ""


class InferenceBranch(Protocol):
    """Protocol implemented by acoustic, semantic, and visual branches."""

    def infer(self, chunk: Any) -> BranchOutput:
        """Infer a normalized risk score and evidence from one chunk."""
