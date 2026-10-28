"""Application logging setup."""

import logging


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a concise process-wide logger and return the project logger."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logging.getLogger("digital_arrest_detector")
