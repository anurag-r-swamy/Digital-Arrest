"""Scheduling boundaries for asynchronous modality work."""

from collections.abc import Callable


def run_once(tasks: list[Callable[[], object]]) -> list[object]:
    """Run configured tasks once; replace with a worker scheduler in production."""
    return [task() for task in tasks]
