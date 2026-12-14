"""Application entry point for VidArrestNet desktop GUI."""

from __future__ import annotations

import logging
import sys
from PySide6 import QtWidgets

from vidarrestnet.config import default_config
from vidarrestnet.ui.main_window import MainWindow


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def main() -> int:
    setup_logging()
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("VidArrestNet")
    app.setOrganizationName("VidArrestNet Research")

    window = MainWindow(default_config)
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
