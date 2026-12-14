"""Always-on-top warning overlay for prominent desktop alerts."""

from __future__ import annotations

import logging
from typing import Callable, Optional
from PySide6 import QtCore, QtGui, QtWidgets

from vidarrestnet.config import RiskLevel
from vidarrestnet.models.engine import DetectionResult
from vidarrestnet.ui.theme import OVERLAY_STYLESHEET, get_risk_visuals

logger = logging.getLogger("vidarrestnet.ui.overlay")


class WarningOverlayDialog(QtWidgets.QDialog):
    """Prominent, always-on-top warning dialog alerting the user to high or critical scam threats."""

    def __init__(
        self,
        result: DetectionResult,
        on_stop_monitoring: Optional[Callable[[], None]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__(parent)
        self.result = result
        self.on_stop_monitoring_cb = on_stop_monitoring

        self._setup_window_flags()
        self._setup_ui()

    def _setup_window_flags(self) -> None:
        # WindowStaysOnTopHint ensures the overlay displays over video calls and other windows
        self.setWindowFlags(
            QtCore.Qt.WindowType.Dialog
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.CustomizeWindowHint
            | QtCore.Qt.WindowType.WindowTitleHint
        )
        self.setModal(True)
        self.resize(680, 480)
        self.setStyleSheet(OVERLAY_STYLESHEET)

    def _setup_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        visuals = get_risk_visuals(self.result.risk_level)

        # Header banner
        header_frame = QtWidgets.QFrame()
        header_frame.setStyleSheet(
            f"background-color: {visuals['bg_color']}; "
            f"border: 2px solid {visuals['border']}; "
            f"border-radius: 8px; padding: 12px;"
        )
        header_layout = QtWidgets.QVBoxLayout(header_frame)

        badge_label = QtWidgets.QLabel(visuals["badge"])
        badge_label.setStyleSheet(
            f"color: {visuals['color']}; font-size: 14px; font-weight: 800; letter-spacing: 1px;"
        )
        header_layout.addWidget(badge_label)

        title_label = QtWidgets.QLabel(visuals["title"])
        title_label.setStyleSheet("color: #ffffff; font-size: 19px; font-weight: bold;")
        title_label.setWordWrap(True)
        header_layout.addWidget(title_label)

        score_type = "Calibrated Model Probability" if self.result.is_probability else "Indicator Confidence Score"
        score_desc = (
            f"{score_type}: {self.result.score:.2f} / 1.00 | "
            f"Timestamp: {self.result.timestamp} | "
            f"Detector: {self.result.detector_version}"
        )
        meta_label = QtWidgets.QLabel(score_desc)
        meta_label.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        header_layout.addWidget(meta_label)

        layout.addWidget(header_frame)

        # Explanation box
        exp_group = QtWidgets.QGroupBox("Detection Reasons & Matched Evidence")
        exp_layout = QtWidgets.QVBoxLayout(exp_group)
        exp_text = QtWidgets.QTextEdit()
        exp_text.setReadOnly(True)
        exp_text.setPlainText(self.result.evidence_summary)
        exp_text.setStyleSheet("background-color: #0f172a; color: #f8fafc; font-size: 13px; border: 1px solid #334155;")
        exp_text.setMaximumHeight(90)
        exp_layout.addWidget(exp_text)
        layout.addWidget(exp_group)

        # Recommended Actions box
        act_group = QtWidgets.QGroupBox("Recommended Immediate Safety Actions")
        act_layout = QtWidgets.QVBoxLayout(act_group)
        actions_list = QtWidgets.QListWidget()
        actions_list.setStyleSheet(
            "background-color: #0f172a; color: #fef08a; font-weight: bold; border: 1px solid #334155;"
        )
        for act in self.result.recommended_actions:
            item = QtWidgets.QListWidgetItem(f"• {act}")
            actions_list.addItem(item)
        act_layout.addWidget(actions_list)
        layout.addWidget(act_group)

        # Footer button row
        btn_layout = QtWidgets.QHBoxLayout()

        stop_btn = QtWidgets.QPushButton("Stop Monitoring Call")
        stop_btn.setObjectName("btn_stop")
        stop_btn.setStyleSheet(
            "background-color: #dc2626; color: white; font-weight: bold; padding: 10px 20px; font-size: 13px; border-radius: 6px;"
        )
        stop_btn.clicked.connect(self._on_stop_clicked)
        btn_layout.addWidget(stop_btn)

        btn_layout.addStretch()

        ack_btn = QtWidgets.QPushButton("I Understand — Acknowledge Warning")
        ack_btn.setStyleSheet(
            "background-color: #3b82f6; color: white; font-weight: bold; padding: 10px 24px; font-size: 13px; border-radius: 6px;"
        )
        ack_btn.clicked.connect(self.accept)
        btn_layout.addWidget(ack_btn)

        layout.addLayout(btn_layout)

    def _on_stop_clicked(self) -> None:
        if self.on_stop_monitoring_cb:
            self.on_stop_monitoring_cb()
        self.close()
