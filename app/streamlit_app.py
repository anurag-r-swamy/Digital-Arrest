"""Minimal UI shell for the offline detector."""

import streamlit as st

from src.alerts.overlay import warning_text


def main() -> None:
    """Render the project scaffold status and safety notice."""
    st.title("Digital Arrest Scam Detector")
    st.info("Prototype scaffold: provision local checkpoints before enabling inference.")
    st.caption(warning_text())


if __name__ == "__main__":
    main()
