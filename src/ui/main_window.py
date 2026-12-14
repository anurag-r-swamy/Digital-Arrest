"""Production-oriented Windows desktop application interface for VidArrestNet."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Optional
from PySide6 import QtCore, QtGui, QtWidgets

from src import __version__
from src.alerts.overlay import WarningOverlayDialog
from src.capture.media_extractor import MediaExtractor
from src.capture.microphone_capture import MicrophoneCaptureService
from src.capture.window_capture import WindowCaptureService
from src.config import RiskCategory, app_config
from src.data.dataset_scanner import DatasetScanner
from src.inference.pipeline import ComprehensiveAnalysisResult, VidArrestNetPipeline
from src.inference.readiness import ModelReadinessManager
from src.training.audio_trainer import train_audio_model
from src.training.fusion_trainer import train_fusion_model
from src.training.transcript_trainer import train_transcript_model
from src.training.video_trainer import train_video_model

logger = logging.getLogger("ui.main")

DARK_STYLE = """
QMainWindow, QDialog, QWidget {
    background-color: #0f172a;
    color: #f8fafc;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    font-size: 13px;
}

QTabWidget::pane {
    border: 1px solid #334155;
    background-color: #1e293b;
    border-radius: 6px;
}

QTabBar::tab {
    background-color: #0f172a;
    color: #94a3b8;
    padding: 10px 20px;
    font-weight: 600;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid #334155;
    margin-right: 4px;
}

QTabBar::tab:selected {
    background-color: #1e293b;
    color: #38bdf8;
    border-bottom: 2px solid #38bdf8;
}

QGroupBox {
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 16px;
    font-weight: bold;
    color: #94a3b8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

QPushButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 18px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #1d4ed8;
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

QTableWidget {
    background-color: #0f172a;
    border: 1px solid #334155;
    gridline-color: #1e293b;
    color: #f8fafc;
    border-radius: 4px;
}

QHeaderView::section {
    background-color: #1e293b;
    color: #94a3b8;
    padding: 8px;
    border: 1px solid #334155;
    font-weight: bold;
}

QProgressBar {
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    background-color: #0f172a;
    color: #ffffff;
    font-weight: bold;
}

QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 5px;
}

QLineEdit, QTextEdit, QComboBox {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 8px;
    color: #f8fafc;
}
"""


class TrainingWorker(QtCore.QThread):
    progress = QtCore.Signal(int, int, float, float, str)
    finished = QtCore.Signal(bool, str)

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name

    def run(self) -> None:
        def on_progress(epoch, total_epochs, tr_loss, val_loss, msg):
            self.progress.emit(epoch, total_epochs, tr_loss, val_loss, msg)

        try:
            if self.model_name == "Video":
                train_video_model(progress_callback=on_progress)
            elif self.model_name == "Audio":
                train_audio_model(progress_callback=on_progress)
            elif self.model_name == "Transcript":
                train_transcript_model(progress_callback=on_progress)
            elif self.model_name == "Fusion":
                train_fusion_model(progress_callback=on_progress)
            self.finished.emit(True, f"Successfully trained {self.model_name} Model!")
        except Exception as e:
            self.finished.emit(False, str(e))


class MainWindow(QtWidgets.QMainWindow):
    """Production Windows desktop interface for VidArrestNet."""

    def __init__(self):
        super().__init__()
        self.pipeline = VidArrestNetPipeline()
        self.scanner = DatasetScanner()
        self.win_capture = WindowCaptureService()
        self.mic_capture = MicrophoneCaptureService()

        self._active_overlay: Optional[WarningOverlayDialog] = None
        self._is_monitoring_live = False
        self._training_worker: Optional[TrainingWorker] = None

        self._setup_window()
        self._setup_ui()
        self.setStyleSheet(DARK_STYLE)

        # Polling timer for live monitoring
        self._live_timer = QtCore.QTimer(self)
        self._live_timer.timeout.connect(self._poll_live_stream)

        # Refresh dataset and model statuses on startup
        self.refresh_model_status()
        self.refresh_dataset_inventory()

    def _setup_window(self) -> None:
        self.setWindowTitle(f"VidArrestNet v{__version__} — Digital Arrest Scam Detection")
        self.resize(1080, 760)

    def _setup_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QVBoxLayout(central)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(10)

        # Top Bar
        top_bar = QtWidgets.QHBoxLayout()
        title_box = QtWidgets.QVBoxLayout()
        app_title = QtWidgets.QLabel(f"🛡️ VidArrestNet <span style='font-size:12px; color:#94a3b8;'>v{__version__}</span>")
        app_title.setStyleSheet("font-size: 20px; font-weight: bold; color: #ffffff;")
        app_sub = QtWidgets.QLabel("Multimodal Deep Learning for Digital Arrest Scam Detection & Real-Time Warning")
        app_sub.setStyleSheet("font-size: 11px; color: #94a3b8;")
        title_box.addWidget(app_title)
        title_box.addWidget(app_sub)
        top_bar.addLayout(title_box)

        top_bar.addStretch()

        self.global_status_badge = QtWidgets.QLabel("● SYSTEM STANDBY")
        self.global_status_badge.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; font-weight: bold; padding: 6px 14px; border-radius: 6px; border: 1px solid #334155;"
        )
        top_bar.addWidget(self.global_status_badge)

        main_layout.addLayout(top_bar)

        # Tabs
        self.tabs = QtWidgets.QTabWidget()
        main_layout.addWidget(self.tabs)

        self._build_live_monitoring_tab()
        self._build_video_upload_tab()
        self._build_model_status_tab()
        self._build_dataset_management_tab()
        self._build_training_studio_tab()
        self._build_history_tab()

    # ==========================================
    # TAB 1: Live Call Analysis
    # ==========================================
    def _build_live_monitoring_tab(self) -> None:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # Capture Control Card
        ctrl_group = QtWidgets.QGroupBox("Live Video Call Ingestion & Authorization")
        ctrl_layout = QtWidgets.QGridLayout(ctrl_group)

        ctrl_layout.addWidget(QtWidgets.QLabel("Select Window / Call Application:"), 0, 0)
        self.window_selector = QtWidgets.QComboBox()
        self.window_selector.addItem("Active Display / Screen Region 1")
        self.window_selector.addItem("Selected Window Stream")
        ctrl_layout.addWidget(self.window_selector, 0, 1)

        self.btn_start_live = QtWidgets.QPushButton("▶ Start Live Monitoring")
        self.btn_start_live.clicked.connect(self._start_live_monitoring)
        ctrl_layout.addWidget(self.btn_start_live, 0, 2)

        self.btn_stop_live = QtWidgets.QPushButton("■ Stop Monitoring")
        self.btn_stop_live.setObjectName("btn_stop")
        self.btn_stop_live.setEnabled(False)
        self.btn_stop_live.clicked.connect(self._stop_live_monitoring)
        ctrl_layout.addWidget(self.btn_stop_live, 0, 3)

        perm_box = QtWidgets.QHBoxLayout()
        self.live_perm_mic = QtWidgets.QLabel("🎤 Microphone: Inactive")
        self.live_perm_mic.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.live_perm_win = QtWidgets.QLabel("🖥️ Screen Capture: Inactive")
        self.live_perm_win.setStyleSheet("color: #94a3b8; font-size: 11px;")
        perm_box.addWidget(self.live_perm_mic)
        perm_box.addWidget(self.live_perm_win)
        perm_box.addStretch()
        ctrl_layout.addLayout(perm_box, 1, 0, 1, 4)

        layout.addWidget(ctrl_group)

        # Assessment Display
        eval_group = QtWidgets.QGroupBox("Live Multimodal Scam Risk Assessment")
        eval_layout = QtWidgets.QVBoxLayout(eval_group)

        risk_row = QtWidgets.QHBoxLayout()
        self.live_risk_badge = QtWidgets.QLabel("[?] AWAITING INPUT")
        self.live_risk_badge.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; font-size: 15px; font-weight: bold; padding: 10px 18px; border-radius: 6px; border: 1px solid #334155;"
        )
        risk_row.addWidget(self.live_risk_badge)

        self.live_conf_bar = QtWidgets.QProgressBar()
        self.live_conf_bar.setRange(0, 100)
        self.live_conf_bar.setValue(0)
        self.live_conf_bar.setFormat("Confidence: %p%")
        risk_row.addWidget(self.live_conf_bar)
        eval_layout.addLayout(risk_row)

        self.live_evidence_label = QtWidgets.QLabel(
            "Status: Ready. Enable monitoring to analyze incoming audio, video frames, and speech transcription."
        )
        self.live_evidence_label.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #334155; padding: 12px; border-radius: 6px; font-size: 12px; color: #f8fafc;"
        )
        self.live_evidence_label.setWordWrap(True)
        eval_layout.addWidget(self.live_evidence_label)

        layout.addWidget(eval_group)

        # Contributing Modalities Grid
        mod_group = QtWidgets.QGroupBox("Contributing Trained Models")
        mod_layout = QtWidgets.QGridLayout(mod_group)

        mod_layout.addWidget(QtWidgets.QLabel("<b>Video Model:</b>"), 0, 0)
        self.live_mod_v = QtWidgets.QLabel("Not Analyzed")
        mod_layout.addWidget(self.live_mod_v, 0, 1)

        mod_layout.addWidget(QtWidgets.QLabel("<b>Audio Model:</b>"), 0, 2)
        self.live_mod_a = QtWidgets.QLabel("Not Analyzed")
        mod_layout.addWidget(self.live_mod_a, 0, 3)

        mod_layout.addWidget(QtWidgets.QLabel("<b>Transcript Model:</b>"), 1, 0)
        self.live_mod_t = QtWidgets.QLabel("Not Analyzed")
        mod_layout.addWidget(self.live_mod_t, 1, 1)

        mod_layout.addWidget(QtWidgets.QLabel("<b>Multimodal Fusion:</b>"), 1, 2)
        self.live_mod_f = QtWidgets.QLabel("Not Analyzed")
        mod_layout.addWidget(self.live_mod_f, 1, 3)

        layout.addWidget(mod_group)
        layout.addStretch()

        self.tabs.addTab(tab, "🎥 Live Call Analysis")

    # ==========================================
    # TAB 2: Uploaded Video Recording Analysis
    # ==========================================
    def _build_video_upload_tab(self) -> None:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        file_group = QtWidgets.QGroupBox("Select Video Recording")
        file_layout = QtWidgets.QHBoxLayout(file_group)

        self.upload_path_edit = QtWidgets.QLineEdit()
        self.upload_path_edit.setPlaceholderText("Select video recording file (MP4, MOV, AVI, MKV)...")
        self.upload_path_edit.setReadOnly(True)
        file_layout.addWidget(self.upload_path_edit, stretch=4)

        btn_browse = QtWidgets.QPushButton("Browse File...")
        btn_browse.clicked.connect(self._browse_upload_video)
        file_layout.addWidget(btn_browse, stretch=1)

        self.btn_analyze_upload = QtWidgets.QPushButton("⚡ Analyze Recording")
        self.btn_analyze_upload.setEnabled(False)
        self.btn_analyze_upload.clicked.connect(self._run_upload_analysis)
        file_layout.addWidget(self.btn_analyze_upload, stretch=1)

        layout.addWidget(file_group)

        # Companion Transcript Box (Optional — can be skipped)
        txt_group = QtWidgets.QGroupBox("Spoken Dialogue / Transcript (Optional — Provide if Available or Skip)")
        txt_layout = QtWidgets.QVBoxLayout(txt_group)

        self.skip_transcript_checkbox = QtWidgets.QCheckBox("Skip Transcript (Analyze Video & Audio Only)")
        self.skip_transcript_checkbox.setChecked(False)
        self.skip_transcript_checkbox.toggled.connect(self._toggle_transcript_input)
        txt_layout.addWidget(self.skip_transcript_checkbox)

        self.upload_transcript_edit = QtWidgets.QTextEdit()
        self.upload_transcript_edit.setPlaceholderText(
            "Optional: Paste spoken dialogue here (or auto-load from <video_name>.txt). Leave blank or check 'Skip Transcript' to analyze without transcript."
        )
        self.upload_transcript_edit.setMaximumHeight(80)
        txt_layout.addWidget(self.upload_transcript_edit)
        layout.addWidget(txt_group)

        # Progress bar
        self.upload_prog_bar = QtWidgets.QProgressBar()
        self.upload_prog_bar.setRange(0, 100)
        self.upload_prog_bar.setValue(0)
        self.upload_prog_bar.setTextVisible(True)
        self.upload_prog_bar.setFormat("Status: Ready")
        layout.addWidget(self.upload_prog_bar)

        # Results Display Card (Risk Status, Prediction Score, Confidence, Emotion Detection, Latency)
        res_group = QtWidgets.QGroupBox("Prediction Results")
        res_layout = QtWidgets.QVBoxLayout(res_group)

        header_grid = QtWidgets.QGridLayout()

        header_grid.addWidget(QtWidgets.QLabel("<b>Risk Status:</b>"), 0, 0)
        self.res_fusion_label = QtWidgets.QLabel("Not Analyzed")
        self.res_fusion_label.setStyleSheet("font-weight: bold; font-size: 16px;")
        header_grid.addWidget(self.res_fusion_label, 0, 1)

        header_grid.addWidget(QtWidgets.QLabel("<b>Prediction Score:</b>"), 0, 2)
        self.res_score_label = QtWidgets.QLabel("N/A")
        self.res_score_label.setStyleSheet("font-size: 14px;")
        header_grid.addWidget(self.res_score_label, 0, 3)

        header_grid.addWidget(QtWidgets.QLabel("<b>Confidence:</b>"), 1, 0)
        self.res_conf_label = QtWidgets.QLabel("N/A")
        self.res_conf_label.setStyleSheet("font-size: 14px;")
        header_grid.addWidget(self.res_conf_label, 1, 1)

        header_grid.addWidget(QtWidgets.QLabel("<b>Prediction Latency:</b>"), 1, 2)
        self.res_time_label = QtWidgets.QLabel("0 ms")
        self.res_time_label.setStyleSheet("font-size: 14px;")
        header_grid.addWidget(self.res_time_label, 1, 3)

        header_grid.addWidget(QtWidgets.QLabel("<b>Vocal Emotion Detection:</b>"), 2, 0)
        self.res_emotion_label = QtWidgets.QLabel("Unavailable")
        self.res_emotion_label.setStyleSheet("font-size: 14px;")
        header_grid.addWidget(self.res_emotion_label, 2, 1)

        header_grid.addWidget(QtWidgets.QLabel("<b>Video Emotion Detection:</b>"), 2, 2)
        self.res_video_emotion_label = QtWidgets.QLabel("Unavailable")
        self.res_video_emotion_label.setStyleSheet("font-size: 14px;")
        header_grid.addWidget(self.res_video_emotion_label, 2, 3)

        res_layout.addLayout(header_grid)
        res_layout.addStretch()

        layout.addWidget(res_group)
        self.tabs.addTab(tab, "📁 Upload Recording Analysis")

    # ==========================================
    # TAB 3: Model Status & Readiness
    # ==========================================
    def _build_model_status_tab(self) -> None:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)

        hdr_row = QtWidgets.QHBoxLayout()
        hdr_row.addWidget(QtWidgets.QLabel("<h3>Trained Model Artifact Status & Prediction Readiness</h3>"))
        hdr_row.addStretch()
        btn_refresh = QtWidgets.QPushButton("🔄 Refresh Status")
        btn_refresh.clicked.connect(self.refresh_model_status)
        hdr_row.addWidget(btn_refresh)
        layout.addLayout(hdr_row)

        self.model_status_table = QtWidgets.QTableWidget(4, 7)
        self.model_status_table.setHorizontalHeaderLabels([
            "Model Name", "Readiness", "Weights Status", "Version", "Last Trained", "Test Accuracy", "Test Macro F1"
        ])
        self.model_status_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.model_status_table)

        self.readiness_notice = QtWidgets.QLabel(
            "Note: Prediction is disabled for models that have not been trained on disk. "
            "To train, place labeled datasets into datasets/ and run training in the Training Studio."
        )
        self.readiness_notice.setStyleSheet("color: #94a3b8; font-style: italic;")
        layout.addWidget(self.readiness_notice)

        self.tabs.addTab(tab, "🧠 Model Status & Readiness")

    # ==========================================
    # TAB 4: Dataset Management
    # ==========================================
    def _build_dataset_management_tab(self) -> None:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)

        hdr_row = QtWidgets.QHBoxLayout()
        hdr_row.addWidget(QtWidgets.QLabel("<h3>Dataset Discovery & Validation Inventory</h3>"))
        hdr_row.addStretch()
        btn_scan = QtWidgets.QPushButton("🔍 Scan Datasets")
        btn_scan.clicked.connect(self.refresh_dataset_inventory)
        hdr_row.addWidget(btn_scan)
        layout.addLayout(hdr_row)

        self.dataset_table = QtWidgets.QTableWidget(4, 6)
        self.dataset_table.setHorizontalHeaderLabels([
            "Modality", "Dataset Status", "Valid Samples", "Corrupt / Missing", "Class Distribution", "Manifest Location"
        ])
        self.dataset_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.dataset_table)

        # Validation logs / errors viewer
        layout.addWidget(QtWidgets.QLabel("<b>Validation Details & Missing Files:</b>"))
        self.dataset_log_edit = QtWidgets.QTextEdit()
        self.dataset_log_edit.setReadOnly(True)
        self.dataset_log_edit.setMaximumHeight(160)
        layout.addWidget(self.dataset_log_edit)

        self.tabs.addTab(tab, "📊 Dataset Management")

    # ==========================================
    # TAB 5: Model Training Studio
    # ==========================================
    def _build_training_studio_tab(self) -> None:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        layout.addWidget(QtWidgets.QLabel("<h3>Model Training Studio</h3>"))

        train_box = QtWidgets.QGroupBox("Train Individual & Multimodal Models")
        t_layout = QtWidgets.QGridLayout(train_box)

        t_layout.addWidget(QtWidgets.QLabel("Select Target Model to Train:"), 0, 0)
        self.train_model_combo = QtWidgets.QComboBox()
        self.train_model_combo.addItem("Video Model (Computer Vision Backbone + Temporal Head)", "Video")
        self.train_model_combo.addItem("Audio Model (Log-Mel Spectrogram 2D CNN)", "Audio")
        self.train_model_combo.addItem("Transcript Model (Transformer Text Classifier)", "Transcript")
        self.train_model_combo.addItem("Multimodal Fusion Model (Fused Representations)", "Fusion")
        t_layout.addWidget(self.train_model_combo, 0, 1)

        self.btn_start_train = QtWidgets.QPushButton("🚀 Start Model Training")
        self.btn_start_train.clicked.connect(self._start_training)
        t_layout.addWidget(self.btn_start_train, 0, 2)

        self.btn_stop_train = QtWidgets.QPushButton("Interrupt")
        self.btn_stop_train.setObjectName("btn_stop")
        self.btn_stop_train.setEnabled(False)
        self.btn_stop_train.clicked.connect(self._stop_training)
        t_layout.addWidget(self.btn_stop_train, 0, 3)

        layout.addWidget(train_box)

        # Progress tracking
        prog_group = QtWidgets.QGroupBox("Real-Time Training Progress & Loss")
        p_layout = QtWidgets.QVBoxLayout(prog_group)

        self.train_status_label = QtWidgets.QLabel("Status: Idle. Ready to train.")
        p_layout.addWidget(self.train_status_label)

        self.train_prog_bar = QtWidgets.QProgressBar()
        self.train_prog_bar.setRange(0, 100)
        self.train_prog_bar.setValue(0)
        p_layout.addWidget(self.train_prog_bar)

        self.train_log_edit = QtWidgets.QTextEdit()
        self.train_log_edit.setReadOnly(True)
        p_layout.addWidget(self.train_log_edit)

        layout.addWidget(prog_group)
        self.tabs.addTab(tab, "⚙️ Model Training Studio")

    # ==========================================
    # TAB 6: Analysis History & Settings
    # ==========================================
    def _build_history_tab(self) -> None:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        layout.addWidget(QtWidgets.QLabel("<h3>Timestamped Analysis History & System Configuration</h3>"))

        self.history_table = QtWidgets.QTableWidget(0, 6)
        self.history_table.setHorizontalHeaderLabels([
            "Timestamp", "Source", "Risk Category", "Confidence", "Duration", "Evidence Summary"
        ])
        self.history_table.horizontalHeader().setSectionResizeMode(5, QtWidgets.QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.history_table)

        btn_row = QtWidgets.QHBoxLayout()
        btn_clear = QtWidgets.QPushButton("Clear History Table")
        btn_clear.clicked.connect(lambda: self.history_table.setRowCount(0))
        btn_row.addWidget(btn_clear)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.tabs.addTab(tab, "🕒 History & Settings")

    # ==========================================
    # UI Logic & Actions
    # ==========================================
    def refresh_model_status(self) -> None:
        status_dict = ModelReadinessManager.check_all_readiness()
        for row, (k, rep) in enumerate(status_dict.items()):
            self.model_status_table.setItem(row, 0, QtWidgets.QTableWidgetItem(rep.model_name))
            readiness_item = QtWidgets.QTableWidgetItem(rep.status)
            if rep.is_ready:
                readiness_item.setForeground(QtGui.QBrush(QtGui.QColor("#22c55e")))
            else:
                readiness_item.setForeground(QtGui.QBrush(QtGui.QColor("#ef4444")))
            self.model_status_table.setItem(row, 1, readiness_item)

            self.model_status_table.setItem(row, 2, QtWidgets.QTableWidgetItem("Available" if rep.weights_exist else "Missing"))
            self.model_status_table.setItem(row, 3, QtWidgets.QTableWidgetItem(rep.version))
            self.model_status_table.setItem(row, 4, QtWidgets.QTableWidgetItem(str(rep.last_trained)))
            acc_str = f"{rep.test_accuracy:.2%}" if rep.test_accuracy is not None else "N/A"
            self.model_status_table.setItem(row, 5, QtWidgets.QTableWidgetItem(acc_str))
            f1_str = f"{rep.test_macro_f1:.2%}" if rep.test_macro_f1 is not None else "N/A"
            self.model_status_table.setItem(row, 6, QtWidgets.QTableWidgetItem(f1_str))

    def refresh_dataset_inventory(self) -> None:
        inv = self.scanner.scan_all()
        log_lines = []
        for row, (k, item) in enumerate(inv.items()):
            self.dataset_table.setItem(row, 0, QtWidgets.QTableWidgetItem(item.modality.capitalize()))
            status_item = QtWidgets.QTableWidgetItem(item.status)
            if item.status == "READY_FOR_TRAINING":
                status_item.setForeground(QtGui.QBrush(QtGui.QColor("#22c55e")))
            else:
                status_item.setForeground(QtGui.QBrush(QtGui.QColor("#ef4444")))
            self.dataset_table.setItem(row, 1, status_item)

            self.dataset_table.setItem(row, 2, QtWidgets.QTableWidgetItem(str(item.valid_samples)))
            missing_count = item.total_samples - item.valid_samples if item.has_manifest else 0
            self.dataset_table.setItem(row, 3, QtWidgets.QTableWidgetItem(str(missing_count)))
            dist_str = ", ".join(f"{cls}: {c}" for cls, c in item.class_distribution.items() if c > 0)
            self.dataset_table.setItem(row, 4, QtWidgets.QTableWidgetItem(dist_str or "Empty"))
            self.dataset_table.setItem(row, 5, QtWidgets.QTableWidgetItem(str(item.manifest_path)))

            if item.errors:
                log_lines.append(f"[{item.modality.upper()} ERRORS]: " + "; ".join(item.errors))
            if item.warnings:
                log_lines.append(f"[{item.modality.upper()} WARNINGS]: " + "; ".join(item.warnings))

        self.dataset_log_edit.setPlainText("\n".join(log_lines) if log_lines else "All dataset manifests and files validated successfully.")

    def _toggle_transcript_input(self, skip: bool) -> None:
        self.upload_transcript_edit.setEnabled(not skip)

    def _browse_upload_video(self) -> None:
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Video Recording", "", "Video Files (*.mp4 *.mov *.avi *.mkv *.webm)"
        )
        if not file_path:
            return

        self.upload_path_edit.setText(file_path)
        self.btn_analyze_upload.setEnabled(True)

        # Auto-detect companion transcript
        companion_txt = MediaExtractor.find_companion_transcript(file_path)
        if companion_txt:
            self.upload_transcript_edit.setPlainText(companion_txt)

    def _run_upload_analysis(self) -> None:
        file_path = self.upload_path_edit.text()
        if not file_path or not Path(file_path).exists():
            return

        self.upload_prog_bar.setValue(10)
        self.upload_prog_bar.setFormat("Validating video and extracting streams...")
        QtWidgets.QApplication.processEvents()

        info = MediaExtractor.inspect_file(file_path)
        if not info.get("valid"):
            QtWidgets.QMessageBox.critical(self, "Invalid Video", f"Error decoding file: {info.get('error')}")
            return

        self.upload_prog_bar.setValue(30)
        self.upload_prog_bar.setFormat("Extracting frames and 16kHz audio track...")
        QtWidgets.QApplication.processEvents()

        frames = MediaExtractor.extract_video_frames(file_path, max_frames=16)
        audio = MediaExtractor.extract_audio_16k(file_path)
        skip_tx = self.skip_transcript_checkbox.isChecked()
        if skip_tx:
            transcript = None
        else:
            transcript = self.upload_transcript_edit.toPlainText().strip() or None

        self.upload_prog_bar.setValue(60)
        self.upload_prog_bar.setFormat("Transcribing audio & running trained multimodal models...")
        QtWidgets.QApplication.processEvents()

        res = self.pipeline.analyze(
            video_frames=frames,
            audio_buffer=audio,
            transcript_text=transcript,
            source="Uploaded recording",
            recording_duration_sec=float(info.get("duration_sec", 0.0)),
            auto_transcribe=not skip_tx,
        )
        if res.transcribed_text and not self.upload_transcript_edit.toPlainText().strip():
            self.upload_transcript_edit.setPlainText(res.transcribed_text)

        self.upload_prog_bar.setValue(100)
        self.upload_prog_bar.setFormat("Analysis Complete")

        self._display_analysis_results(res)

    def _display_analysis_results(self, res: ComprehensiveAnalysisResult) -> None:
        # Results fields: Risk Status, Model Accuracy, Confidence, and Emotion Detection only
        self.res_fusion_label.setText(res.final_risk_category.value.upper())
        if res.final_risk_category in (RiskCategory.HIGH, RiskCategory.CRITICAL):
            self.res_fusion_label.setStyleSheet("color: #ef4444; font-weight: bold; font-size: 16px;")
        elif res.final_risk_category == RiskCategory.MODERATE:
            self.res_fusion_label.setStyleSheet("color: #f59e0b; font-weight: bold; font-size: 16px;")
        else:
            self.res_fusion_label.setStyleSheet("color: #22c55e; font-weight: bold; font-size: 16px;")

        self.res_score_label.setText(
            f"{res.final_scam_prob:.2f} ({res.final_scam_prob * 100:.1f}%)"
            if res.final_scam_prob is not None
            else "N/A"
        )
        self.res_conf_label.setText(f"{res.final_confidence_pct:.1f}%" if res.final_confidence_pct is not None else "N/A")
        self.res_time_label.setText(f"{res.processing_duration_ms:.1f} ms")
        self.res_emotion_label.setText(
            f"{res.detected_emotion} ({res.emotion_confidence_pct:.1f}%)"
            if res.emotion_confidence_pct is not None
            else res.detected_emotion
        )
        self.res_video_emotion_label.setText(
            f"{res.detected_video_emotion} ({res.video_emotion_confidence_pct:.1f}%)"
            if res.video_emotion_confidence_pct is not None
            else res.detected_video_emotion
        )

        # Add to history table
        row = self.history_table.rowCount()
        self.history_table.insertRow(row)
        self.history_table.setItem(row, 0, QtWidgets.QTableWidgetItem(res.end_time))
        self.history_table.setItem(row, 1, QtWidgets.QTableWidgetItem(res.source))
        self.history_table.setItem(row, 2, QtWidgets.QTableWidgetItem(res.final_risk_category.value))
        self.history_table.setItem(row, 3, QtWidgets.QTableWidgetItem(f"{res.final_confidence_pct:.1f}%" if res.final_confidence_pct else "N/A"))
        dur_str = f"{res.recording_duration_sec:.1f}s" if res.recording_duration_sec else f"{res.processing_duration_ms:.0f}ms"
        self.history_table.setItem(row, 4, QtWidgets.QTableWidgetItem(dur_str))
        self.history_table.setItem(row, 5, QtWidgets.QTableWidgetItem("; ".join(res.combined_evidence[:2]) or "Routine"))

        # Trigger Always-On-Top Warning Overlay if High or Critical
        if res.should_alert or res.is_critical_escalation:
            self._trigger_warning_overlay(res)

    def _trigger_warning_overlay(self, res: ComprehensiveAnalysisResult) -> None:
        if self._active_overlay and self._active_overlay.isVisible():
            self._active_overlay.close()

        self._active_overlay = WarningOverlayDialog(
            risk_category=res.final_risk_category,
            confidence_pct=res.final_confidence_pct or 0.0,
            scam_prob=res.final_scam_prob or 0.0,
            evidence=res.combined_evidence,
            recommended_actions=res.recommended_actions,
            on_stop_monitoring=self._stop_live_monitoring,
            parent=self,
        )
        self._active_overlay.show()

    def _start_live_monitoring(self) -> None:
        self.win_capture.start()
        self.mic_capture.start()
        self._is_monitoring_live = True

        self.global_status_badge.setText("● LIVE MONITORING ACTIVE")
        self.global_status_badge.setStyleSheet(
            "background-color: #052e16; color: #22c55e; font-weight: bold; padding: 6px 14px; border-radius: 6px; border: 1px solid #16a34a;"
        )
        self.live_perm_mic.setText("🎤 Microphone: Listening")
        self.live_perm_mic.setStyleSheet("color: #22c55e; font-size: 11px;")
        self.live_perm_win.setText("🖥️ Screen Capture: Active")
        self.live_perm_win.setStyleSheet("color: #22c55e; font-size: 11px;")

        self.btn_start_live.setEnabled(False)
        self.btn_stop_live.setEnabled(True)
        self._live_timer.start(2000)

    def _stop_live_monitoring(self) -> None:
        self._live_timer.stop()
        self.win_capture.stop()
        self.mic_capture.stop()
        self._is_monitoring_live = False

        self.global_status_badge.setText("● SYSTEM STANDBY")
        self.global_status_badge.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; font-weight: bold; padding: 6px 14px; border-radius: 6px; border: 1px solid #334155;"
        )
        self.live_perm_mic.setText("🎤 Microphone: Inactive")
        self.live_perm_mic.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.live_perm_win.setText("🖥️ Screen Capture: Inactive")
        self.live_perm_win.setStyleSheet("color: #94a3b8; font-size: 11px;")

        self.btn_start_live.setEnabled(True)
        self.btn_stop_live.setEnabled(False)

    def _poll_live_stream(self) -> None:
        if not self._is_monitoring_live:
            return

        frame = self.win_capture.get_latest_frame()
        audio = self.mic_capture.get_latest_audio()

        frames = [frame] if frame is not None else None
        res = self.pipeline.analyze(
            video_frames=frames,
            audio_buffer=audio,
            transcript_text=None,
            source="Live video call",
            auto_transcribe=True,
        )

        self.live_risk_badge.setText(f"● {res.final_risk_category.value.upper()}")
        if res.final_risk_category in (RiskCategory.HIGH, RiskCategory.CRITICAL):
            self.live_risk_badge.setStyleSheet("background-color: #450a0a; color: #ef4444; font-size: 15px; font-weight: bold; padding: 10px 18px; border-radius: 6px; border: 1px solid #dc2626;")
        elif res.final_risk_category == RiskCategory.MODERATE:
            self.live_risk_badge.setStyleSheet("background-color: #422006; color: #f59e0b; font-size: 15px; font-weight: bold; padding: 10px 18px; border-radius: 6px; border: 1px solid #d97706;")
        else:
            self.live_risk_badge.setStyleSheet("background-color: #052e16; color: #22c55e; font-size: 15px; font-weight: bold; padding: 10px 18px; border-radius: 6px; border: 1px solid #16a34a;")

        self.live_conf_bar.setValue(int(res.final_confidence_pct or 0))
        self.live_mod_v.setText(res.video_result.status)
        self.live_mod_a.setText(res.audio_result.status)
        self.live_mod_t.setText(res.transcript_result.status)
        self.live_mod_f.setText(res.fusion_status)

        self.live_evidence_label.setText(
            f"Latency: {res.processing_duration_ms:.1f} ms | Risk: {res.final_risk_category.value} | "
            f"Contributing: Video={res.video_result.prediction_label}, Audio={res.audio_result.prediction_label}, Text={res.transcript_result.prediction_label}"
        )

        if res.should_alert or res.is_critical_escalation:
            self._trigger_warning_overlay(res)

    # ==========================================
    # Training Execution
    # ==========================================
    def _start_training(self) -> None:
        target_model = self.train_model_combo.currentData()
        self.btn_start_train.setEnabled(False)
        self.btn_stop_train.setEnabled(True)
        self.train_prog_bar.setValue(0)
        self.train_log_edit.clear()

        self.train_status_label.setText(f"Status: Training {target_model} Model...")

        self._training_worker = TrainingWorker(target_model)
        self._training_worker.progress.connect(self._on_training_progress)
        self._training_worker.finished.connect(self._on_training_finished)
        self._training_worker.start()

    def _stop_training(self) -> None:
        if self._training_worker and self._training_worker.isRunning():
            self._training_worker.terminate()
            self._training_worker.wait()
            self.train_status_label.setText("Status: Training Interrupted by User.")
            self.btn_start_train.setEnabled(True)
            self.btn_stop_train.setEnabled(False)

    @QtCore.Slot(int, int, float, float, str)
    def _on_training_progress(self, epoch: int, total_epochs: int, tr_loss: float, val_loss: float, msg: str) -> None:
        pct = int((epoch / max(1, total_epochs)) * 100)
        self.train_prog_bar.setValue(pct)
        self.train_status_label.setText(f"Status: {msg}")
        self.train_log_edit.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    @QtCore.Slot(bool, str)
    def _on_training_finished(self, success: bool, message: str) -> None:
        self.btn_start_train.setEnabled(True)
        self.btn_stop_train.setEnabled(False)
        self.train_prog_bar.setValue(100 if success else 0)

        if success:
            self.train_status_label.setText(f"Status: {message}")
            QtWidgets.QMessageBox.information(self, "Training Complete", message)
        else:
            self.train_status_label.setText(f"Status: Error - {message}")
            QtWidgets.QMessageBox.critical(self, "Training Error", f"Training failed: {message}")

        self.refresh_model_status()


def launch_app() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(app_config.app_name)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(launch_app())
