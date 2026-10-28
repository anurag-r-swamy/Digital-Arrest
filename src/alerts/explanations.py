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


def explain_branches(
    score: float,
    level: str,
    branch_outputs: dict[str, object],
    summary: str = "",
) -> str:
    """Explain the alert by branch without overstating model certainty."""
    parts = [f"{level} advisory risk ({score:.1f}/100)."]
    for name, output in branch_outputs.items():
        branch_score = float(getattr(output, "score", 0.0)) * 100.0
        detail = str(getattr(output, "explanation", "")).strip()
        parts.append(f"{name}: {branch_score:.1f}/100. {detail}".strip())
    if summary:
        parts.append(summary)
    return " ".join(parts)
