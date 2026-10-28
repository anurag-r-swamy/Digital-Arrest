"""Convenience inference entry point for the composite visual branch."""

from typing import Any

from src.utils.interfaces import BranchOutput
from src.visual.model import VisualBranch


def infer(chunk: Any, config: dict[str, Any] | None = None) -> BranchOutput:
    """Run visual inference through the common branch interface."""
    return VisualBranch(config).infer(chunk)
