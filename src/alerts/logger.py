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
