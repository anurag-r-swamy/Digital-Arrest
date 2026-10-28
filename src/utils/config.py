"""Configuration loading and validation helpers."""

from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from ``path`` without applying hidden defaults."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load configuration files.") from exc

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")
    return data


def resolve_path(config_path: str | Path, configured_path: str) -> Path:
    """Resolve a relative asset path relative to its configuration file."""
    candidate = Path(configured_path)
    return candidate if candidate.is_absolute() else Path(config_path).parent / candidate
