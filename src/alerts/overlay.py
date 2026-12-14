"""Always-on-top desktop warning dialog for immediate user protection."""

from __future__ import annotations

from typing import Callable, List, Optional
from PySide6 import QtCore, QtGui, QtWidgets

from src.config import RiskCategory


class WarningOverlayDialog(QtWidgets.QDialog):
    """Prominent, always-on-top warning dialog overlaying video calls."""

    def __init__(
        self,
        risk_category: RiskCategory,
        confidence_pct: float,
        scam_prob: float,
        evidence: List[str],
        recommended_actions: List[str],
        on_stop_monitoring: Optional[Callable[[], None]] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__(parent)
        self.risk_category = risk_category
        self.confidence_pct = confidence_pct
        self.scam_prob = scam_prob
        self.evidence = evidence
        self.recommended_actions = recommended_actions
        self.on_stop_monitoring = on_stop_monitoring

        self._setup_window()
        self._setup_ui()

    def _setup_window(self) -> None:
        self.setWindowFlags(
            QtCore.Qt.WindowType.Dialog
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.CustomizeWindowHint
            | QtCore.Qt.WindowType.WindowTitleHint
        )
        self.setModal(True)
        self.resize(700, 520)
        self.setStyleSheet("""
            QDialog {
                background-color: #0f172a;
                border: 3px solid #dc2626;
                border-radius: 10px;
                color: #ffffff;
                font-family: 'Segoe UI', Tahoma, sans-serif;
            }
        """)

    def _setup_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        is_critical = self.risk_category == RiskCategory.CRITICAL
        banner_bg = "#450a0a" if is_critical else "#431407"
        banner_border = "#ef4444" if is_critical else "#f97316"
        banner_color = "#f87171" if is_critical else "#fb923c"
        title_text = (
            "CRITICAL WARNING — POSSIBLE FRAUD OR COERCION"
            if is_critical
            else "POSSIBLE DIGITAL ARREST SCAM DETECTED"
        )

        header = QtWidgets.QFrame()
        header.setStyleSheet(f"background-color: {banner_bg}; border: 2px solid {banner_border}; border-radius: 8px; padding: 12px;")
        h_layout = QtWidgets.QVBoxLayout(header)

        badge = QtWidgets.QLabel(f"● {self.risk_category.value.upper()} RISK DETECTED")
        badge.setStyleSheet(f"color: {banner_color}; font-size: 14px; font-weight: 800; letter-spacing: 1px;")
        h_layout.addWidget(badge)

        title = QtWidgets.QLabel(title_text)
        title.setStyleSheet("color: #ffffff; font-size: 18px; font-weight: bold;")
        title.setWordWrap(True)
        h_layout.addWidget(title)

        stats = QtWidgets.QLabel(f"Model Confidence: {self.confidence_pct:.1f}% | Assessed Scam Probability: {self.scam_prob:.2f}")
        stats.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        h_layout.addWidget(stats)

        layout.addWidget(header)

        # Matched Evidence
        ev_group = QtWidgets.QGroupBox("Detected Indicators & Evidence")
        ev_group.setStyleSheet("color: #94a3b8; font-weight: bold;")
        ev_layout = QtWidgets.QVBoxLayout(ev_group)
        ev_list = QtWidgets.QListWidget()
        ev_list.setStyleSheet("background-color: #1e293b; color: #f8fafc; font-size: 12px; border: 1px solid #334155;")
        for item in self.evidence:
            ev_list.addItem(f"• {item}")
        if not self.evidence:
            ev_list.addItem("• Coercive authority patterns detected by trained multimodal models.")
        ev_layout.addWidget(ev_list)
        layout.addWidget(ev_group)

        # Actionable Advice
        act_group = QtWidgets.QGroupBox("Mandatory Safety Recommendations")
        act_group.setStyleSheet("color: #94a3b8; font-weight: bold;")
        act_layout = QtWidgets.QVBoxLayout(act_group)
        act_list = QtWidgets.QListWidget()
        act_list.setStyleSheet("background-color: #1e293b; color: #fef08a; font-weight: bold; border: 1px solid #334155;")
        for item in self.recommended_actions:
            act_list.addItem(f"• {item}")
        act_layout.addWidget(act_list)
        layout.addWidget(act_group)

        # Buttons
        btn_layout = QtWidgets.QHBoxLayout()

        stop_btn = QtWidgets.QPushButton("Stop Monitoring Call")
        stop_btn.setStyleSheet("background-color: #dc2626; color: white; font-weight: bold; padding: 10px 18px; border-radius: 6px;")
        stop_btn.clicked.connect(self._handle_stop)
        btn_layout.addWidget(stop_btn)

        btn_layout.addStretch()

        ack_btn = QtWidgets.QPushButton("I Understand — Acknowledge Warning")
        ack_btn.setStyleSheet("background-color: #2563eb; color: white; font-weight: bold; padding: 10px 24px; border-radius: 6px;")
        ack_btn.clicked.connect(self.accept)
        btn_layout.addWidget(ack_btn)

        layout.addLayout(btn_layout)

    def _handle_stop(self) -> None:
        if self.on_stop_monitoring:
            self.on_stop_monitoring()
        self.close()
