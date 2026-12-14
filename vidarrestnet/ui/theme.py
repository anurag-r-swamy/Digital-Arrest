"""Accessible themes, stylesheets, and visual indicators for VidArrestNet."""

from __future__ import annotations

from vidarrestnet.config import RiskLevel

DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #1a1c23;
    color: #e2e8f0;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    font-size: 13px;
}

QGroupBox {
    border: 1px solid #334155;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 14px;
    font-weight: bold;
    color: #94a3b8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}

QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 5px;
    padding: 8px 16px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #1d4ed8;
}

QPushButton:pressed {
    background-color: #1e40af;
}

QPushButton:disabled {
    background-color: #334155;
    color: #64748b;
}

QPushButton#btn_stop {
    background-color: #dc2626;
}

QPushButton#btn_stop:hover {
    background-color: #b91c1c;
}

QPushButton#btn_demo {
    background-color: #0891b2;
}

QPushButton#btn_demo:hover {
    background-color: #0e7490;
}

QComboBox, QLineEdit, QTextEdit {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 6px;
    color: #f8fafc;
}

QComboBox::drop-down {
    border: none;
}

QComboBox QAbstractItemView {
    background-color: #0f172a;
    color: #f8fafc;
    selection-background-color: #2563eb;
}

QTableWidget {
    background-color: #0f172a;
    border: 1px solid #334155;
    gridline-color: #1e293b;
    color: #f8fafc;
}

QHeaderView::section {
    background-color: #1e293b;
    color: #94a3b8;
    padding: 6px;
    border: 1px solid #334155;
    font-weight: bold;
}

QLabel {
    color: #e2e8f0;
}

QProgressBar {
    border: 1px solid #334155;
    border-radius: 4px;
    text-align: center;
    background-color: #0f172a;
    color: #ffffff;
    font-weight: bold;
}

QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 3px;
}
"""

OVERLAY_STYLESHEET = """
QDialog {
    background-color: #111827;
    border: 3px solid #dc2626;
    border-radius: 10px;
    color: #ffffff;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
"""


def get_risk_visuals(risk: RiskLevel) -> dict:
    """Returns accessible colors, text badges, and symbols for each risk level."""
    if risk == RiskLevel.CRITICAL:
        return {
            "badge": "[!] CRITICAL WARNING",
            "color": "#dc2626",
            "bg_color": "#450a0a",
            "border": "#ef4444",
            "icon": "ALERT",
            "title": "CRITICAL WARNING — POSSIBLE FRAUD OR COERCION",
        }
    elif risk == RiskLevel.HIGH:
        return {
            "badge": "[!] HIGH RISK",
            "color": "#ea580c",
            "bg_color": "#431407",
            "border": "#f97316",
            "icon": "WARNING",
            "title": "POSSIBLE DIGITAL ARREST SCAM",
        }
    elif risk == RiskLevel.MODERATE:
        return {
            "badge": "[*] MODERATE RISK",
            "color": "#eab308",
            "bg_color": "#422006",
            "border": "#facc15",
            "icon": "CAUTION",
            "title": "SUSPICIOUS CONTEXT DETECTED",
        }
    elif risk == RiskLevel.LOW:
        return {
            "badge": "[OK] LOW RISK",
            "color": "#16a34a",
            "bg_color": "#052e16",
            "border": "#22c55e",
            "icon": "SECURE",
            "title": "NO SIGNIFICANT SCAM INDICATORS",
        }
    else:
        return {
            "badge": "[?] INCONCLUSIVE",
            "color": "#94a3b8",
            "bg_color": "#1e293b",
            "border": "#64748b",
            "icon": "UNKNOWN",
            "title": "INCONCLUSIVE / INSUFFICIENT DATA",
        }
