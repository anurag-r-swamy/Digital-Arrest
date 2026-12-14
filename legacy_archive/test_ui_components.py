"""Integration tests for PySide6 MainWindow and WarningOverlayDialog."""

import pytest
from PySide6 import QtCore, QtWidgets

from vidarrestnet.config import RiskLevel, default_config
from vidarrestnet.models.engine import DetectionResult
from vidarrestnet.ui.main_window import MainWindow
from vidarrestnet.ui.overlay import WarningOverlayDialog


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(["--platform", "offscreen"])
    return app


def test_main_window_init_and_state(qapp):
    win = MainWindow(default_config)
    assert win.is_monitoring is False
    assert win.btn_start.isEnabled() is True
    assert win.btn_stop.isEnabled() is False

    # Start monitoring on demo stream
    win.start_monitoring()
    assert win.is_monitoring is True
    assert win.btn_start.isEnabled() is False
    assert win.btn_stop.isEnabled() is True

    # Stop monitoring
    win.stop_monitoring()
    assert win.is_monitoring is False
    assert win.btn_start.isEnabled() is True
    assert win.btn_stop.isEnabled() is False
    win.close()


def test_warning_overlay_init_and_actions(qapp):
    result = DetectionResult(
        risk_level=RiskLevel.CRITICAL,
        score=0.96,
        is_probability=False,
        evidence_summary="Coercive payment demand for fake bail.",
        matched_indicators=[],
        available_modalities=[],
        missing_modalities=[],
        detector_version="TestDetector-v1.0",
        processing_duration_ms=1.5,
        recommended_actions=["DO NOT transfer money", "Hang up call immediately"],
        timestamp="2026-11-18T10:00:00",
        is_inconclusive=False,
        should_alert_user=True,
    )

    stopped = [False]

    def on_stop():
        stopped[0] = True

    dialog = WarningOverlayDialog(result=result, on_stop_monitoring=on_stop)
    assert dialog.isModal() is True

    # Trigger stop button
    dialog._on_stop_clicked()
    assert stopped[0] is True
