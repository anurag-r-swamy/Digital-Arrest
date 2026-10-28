"""Human-readable alert explanations."""

WARNING_TEXT = (
    "Possible Digital Arrest Scam. Real police never arrest over video call "
    "or ask for money. Hang up and call 1930."
)


def explain(labels: dict[str, object], score: float) -> str:
    """Describe the evidence used for an alert without overstating certainty."""
    evidence = ", ".join(str(key) for key, value in labels.items() if value)
    suffix = f" Evidence: {evidence}." if evidence else ""
    return f"Risk score {score:.1f}/100 is an advisory signal; verify independently.{suffix}"
