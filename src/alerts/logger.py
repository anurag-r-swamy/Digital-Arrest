"""Optional local JSONL alert logger."""

import json
from pathlib import Path
from typing import Any


def log_alert(path: str | Path, event: dict[str, Any]) -> None:
    """Append one JSON event to a configured local path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=True) + "\n")


class AlertLogger:
    """Optional reusable local JSONL logger."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None

    def write(self, event: dict[str, Any]) -> None:
        """Write only when a local path was configured."""
        if self.path is not None:
            log_alert(self.path, event)
