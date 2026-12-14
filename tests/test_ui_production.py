"""Integration tests for PySide6 MainWindow and WarningOverlayDialog."""

import pytest
from PySide6 import QtWidgets

from src.alerts.overlay import WarningOverlayDialog
from src.config import RiskCategory
from src.ui.main_window import MainWindow


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(["--platform", "offscreen"])
    return app


def test_main_window_tabs_and_controls(qapp):
    win = MainWindow()
    assert win.tabs.count() == 6
    assert win.btn_start_live.isEnabled() is True
    assert win.btn_stop_live.isEnabled() is False

    # Start and stop live monitoring
    win._start_live_monitoring()
    assert win._is_monitoring_live is True
    assert win.btn_start_live.isEnabled() is False
    assert win.btn_stop_live.isEnabled() is True

    win._stop_live_monitoring()
    assert win._is_monitoring_live is False
    assert win.btn_start_live.isEnabled() is True
    assert win.btn_stop_live.isEnabled() is False
    win.close()


def test_warning_overlay_dialog(qapp):
    stopped = [False]

    def on_stop():
        stopped[0] = True

    dialog = WarningOverlayDialog(
        risk_category=RiskCategory.CRITICAL,
        confidence_pct=92.5,
        scam_prob=0.95,
        evidence=["Claimed to be CBI DCP", "Demanded instant transfer to safe account"],
        recommended_actions=["Do not transfer money", "Hang up call immediately"],
        on_stop_monitoring=on_stop,
    )
    assert dialog.isModal() is True
    dialog._handle_stop()
    assert stopped[0] is True
