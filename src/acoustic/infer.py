"""Convenience inference entry point for the acoustic branch."""

from typing import Any

from src.acoustic.model import AcousticBranch
from src.utils.interfaces import BranchOutput


def infer(chunk: Any, config: dict[str, Any] | None = None) -> BranchOutput:
    """Run acoustic inference through the common branch interface."""
    return AcousticBranch(config).infer(chunk)
