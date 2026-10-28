"""Optional local warning overlay boundary."""

from src.alerts.explanations import WARNING_TEXT


def warning_text() -> str:
    """Return the standard user safety warning."""
    return WARNING_TEXT


def show_overlay(enabled: bool = True) -> str | None:
    """Return warning content for a UI layer when enabled."""
    return WARNING_TEXT if enabled else None
