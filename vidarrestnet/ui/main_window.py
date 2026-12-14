"""Main native Windows monitoring window for VidArrestNet."""

from __future__ import annotations

import logging
from typing import Optional
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from vidarrestnet import __version__
from vidarrestnet.capture import (
    BaseCaptureAdapter,
    FileInputAdapter,
    MicrophoneCaptureAdapter,
    MockDemoStreamAdapter,
    WindowScreenCaptureAdapter,
)
from vidarrestnet.config import AppConfig, CaptureSourceType, RiskLevel, default_config
from vidarrestnet.demo.scenarios import DEMO_SCENARIOS, DemoScenario, get_scenario_by_id
from vidarrestnet.modalities.metadata import SessionContext
from vidarrestnet.models.engine import DetectionEngine, DetectionResult
from vidarrestnet.storage.db import StorageManager
from vidarrestnet.storage.privacy import PRIVACY_NOTICE_TEXT, PrivacyConsent
from vidarrestnet.ui.overlay import WarningOverlayDialog
from vidarrestnet.ui.theme import DARK_STYLESHEET, get_risk_visuals

logger = logging.getLogger("vidarrestnet.ui.main")


class AnalysisWorker(QtCore.QObject):
    """Background worker executing multimodal inference without freezing the UI."""

    finished = QtCore.Signal(object)  # DetectionResult

    def __init__(self, engine: DetectionEngine):
        super().__init__()
        self.engine = engine

    @QtCore.Slot(object, object, object, object)
    def run_analysis(
        self,
        transcript: Optional[str],
        frame: Optional[np.ndarray],
        audio: Optional[np.ndarray],
        ctx: Optional[SessionContext],
    ) -> None:
        result = self.engine.analyze(
            transcript_text=transcript,
            video_frame=frame,
            audio_buffer=audio,
            session_context=ctx,
        )
        self.finished.emit(result)


class MainWindow(QtWidgets.QMainWindow):
    """Native Windows desktop interface for VidArrestNet."""

    request_analysis = QtCore.Signal(object, object, object, object)

    def __init__(self, config: Optional[AppConfig] = None):
        super().__init__()
        self.config = config or default_config
        self.config.ensure_directories()

        self.engine = DetectionEngine(self.config)
        self.storage = StorageManager(
            db_path=self.config.storage.db_path,
            enabled=self.config.storage.enable_event_logging,
        )

        self.consent = PrivacyConsent()
        self.active_adapter: Optional[BaseCaptureAdapter] = None
        self.session_id: str = "init"
        self.is_monitoring: bool = False

        self._active_overlay: Optional[WarningOverlayDialog] = None
        self._init_thread()
        self._setup_ui()
        self.setStyleSheet(DARK_STYLESHEET)

        # Periodic timer for checking live capture adapter stream
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._poll_capture_stream)

    def _init_thread(self) -> None:
        self.thread = QtCore.QThread(self)
        self.worker = AnalysisWorker(self.engine)
        self.worker.moveToThread(self.thread)
        self.request_analysis.connect(self.worker.run_analysis)
        self.worker.finished.connect(self._handle_detection_result)
        self.thread.start()

    def _setup_ui(self) -> None:
        self.setWindowTitle(f"VidArrestNet v{__version__} — Digital Arrest Scam Detection & Warning System")
        self.resize(920, 680)

        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(12)

        # 1. Header Bar: Branding & Monitoring Status
        header_layout = QtWidgets.QHBoxLayout()

        brand_layout = QtWidgets.QVBoxLayout()
        title_label = QtWidgets.QLabel(f"🛡️ VidArrestNet <span style='font-size:12px; color:#94a3b8;'>v{__version__}</span>")
        title_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #ffffff;")
        subtitle_label = QtWidgets.QLabel("Multimodal Deep Learning Framework for Detecting Digital Arrest Scams (Windows Local)")
        subtitle_label.setStyleSheet("font-size: 11px; color: #94a3b8;")
        brand_layout.addWidget(title_label)
        brand_layout.addWidget(subtitle_label)
        header_layout.addLayout(brand_layout)

        header_layout.addStretch()

        # Monitoring Status Badge
        self.status_badge = QtWidgets.QLabel("● MONITORING INACTIVE")
        self.status_badge.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; font-weight: bold; padding: 6px 14px; border-radius: 6px; border: 1px solid #334155;"
        )
        header_layout.addWidget(self.status_badge)

        self.settings_btn = QtWidgets.QPushButton("⚙ Settings & Privacy")
        self.settings_btn.setStyleSheet("background-color: #334155; color: #f8fafc;")
        self.settings_btn.clicked.connect(self._open_settings_dialog)
        header_layout.addWidget(self.settings_btn)

        main_layout.addLayout(header_layout)

        # 2. Capture Controls & Permission Indicators
        cap_group = QtWidgets.QGroupBox("Authorized Capture Controls & Source Selector")
        cap_layout = QtWidgets.QGridLayout(cap_group)

        cap_layout.addWidget(QtWidgets.QLabel("Capture Source:"), 0, 0)
        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.addItem("Demo Simulation Stream (Synthetic Scenarios)", CaptureSourceType.DEMO_STREAM)
        self.source_combo.addItem("Screen / Window Region Capture", CaptureSourceType.SCREEN_WINDOW)
        self.source_combo.addItem("Authorized Microphone Stream", CaptureSourceType.MICROPHONE)
        self.source_combo.addItem("User-Selected Media / Transcript File", CaptureSourceType.FILE_INPUT)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        cap_layout.addWidget(self.source_combo, 0, 1, 1, 2)

        self.btn_start = QtWidgets.QPushButton("▶ Start Monitoring")
        self.btn_start.clicked.connect(self.start_monitoring)
        cap_layout.addWidget(self.btn_start, 0, 3)

        self.btn_stop = QtWidgets.QPushButton("■ Stop Monitoring")
        self.btn_stop.setObjectName("btn_stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_monitoring)
        cap_layout.addWidget(self.btn_stop, 0, 4)

        # Permission indicators row
        perm_layout = QtWidgets.QHBoxLayout()
        self.mic_perm_label = QtWidgets.QLabel("🎤 Mic Permission: Explicit Consent Needed")
        self.mic_perm_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.screen_perm_label = QtWidgets.QLabel("🖥️ Screen Capture: User Authorization Needed")
        self.screen_perm_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        perm_layout.addWidget(self.mic_perm_label)
        perm_layout.addWidget(self.screen_perm_label)
        perm_layout.addStretch()
        cap_layout.addLayout(perm_layout, 1, 0, 1, 5)

        main_layout.addWidget(cap_group)

        # 3. Demo Mode Quick Panel
        demo_group = QtWidgets.QGroupBox("Interactive Demo Mode (Offline Scenarios — No External Datasets Needed)")
        demo_layout = QtWidgets.QHBoxLayout(demo_group)

        self.demo_combo = QtWidgets.QComboBox()
        for sc in DEMO_SCENARIOS:
            self.demo_combo.addItem(f"{sc.title} — [{sc.expected_risk.value}]", sc.scenario_id)
        demo_layout.addWidget(self.demo_combo, stretch=3)

        self.btn_run_demo = QtWidgets.QPushButton("⚡ Analyze Selected Scenario")
        self.btn_run_demo.setObjectName("btn_demo")
        self.btn_run_demo.clicked.connect(self._run_selected_demo)
        demo_layout.addWidget(self.btn_run_demo, stretch=1)

        main_layout.addWidget(demo_group)

        # 4. Current Threat Assessment & Explainable Insights
        risk_group = QtWidgets.QGroupBox("Live Risk Assessment & Explainable Evidence")
        risk_layout = QtWidgets.QVBoxLayout(risk_group)

        top_risk_row = QtWidgets.QHBoxLayout()
        self.risk_badge = QtWidgets.QLabel("[?] INCONCLUSIVE")
        self.risk_badge.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; font-size: 14px; font-weight: bold; padding: 8px 16px; border-radius: 6px; border: 1px solid #334155;"
        )
        top_risk_row.addWidget(self.risk_badge)

        self.score_progress = QtWidgets.QProgressBar()
        self.score_progress.setRange(0, 100)
        self.score_progress.setValue(0)
        self.score_progress.setFormat("Confidence Score: %p%")
        top_risk_row.addWidget(self.score_progress)

        risk_layout.addLayout(top_risk_row)

        self.explanation_label = QtWidgets.QLabel("Awaiting authorized monitoring input or demo scenario selection...")
        self.explanation_label.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #334155; padding: 10px; border-radius: 6px; font-size: 12px; color: #f8fafc;"
        )
        self.explanation_label.setWordWrap(True)
        risk_layout.addWidget(self.explanation_label)

        main_layout.addWidget(risk_group)

        # 5. Warning History Table
        hist_group = QtWidgets.QGroupBox("Recent Detection Event History")
        hist_layout = QtWidgets.QVBoxLayout(hist_group)

        self.history_table = QtWidgets.QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["Timestamp", "Risk Level", "Score", "Matched Evidence Summary"])
        self.history_table.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.history_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        hist_layout.addWidget(self.history_table)

        main_layout.addWidget(hist_group)

        # 6. Bottom Controls
        bottom_layout = QtWidgets.QHBoxLayout()
        self.source_status_label = QtWidgets.QLabel("Status: Standby. Ready to monitor.")
        self.source_status_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        bottom_layout.addWidget(self.source_status_label)

        bottom_layout.addStretch()

        self.btn_exit = QtWidgets.QPushButton("Exit Application")
        self.btn_exit.setStyleSheet("background-color: #334155; color: white;")
        self.btn_exit.clicked.connect(self.close)
        bottom_layout.addWidget(self.btn_exit)

        main_layout.addLayout(bottom_layout)

    def _on_source_changed(self) -> None:
        source_type = self.source_combo.currentData()
        if self.is_monitoring:
            self.stop_monitoring()

        if source_type == CaptureSourceType.SCREEN_WINDOW:
            self.screen_perm_label.setText("🖥️ Screen Capture: Window Selection Permitted")
            self.screen_perm_label.setStyleSheet("color: #22c55e; font-size: 11px;")
        elif source_type == CaptureSourceType.MICROPHONE:
            self.mic_perm_label.setText("🎤 Mic Permission: Audio Recording Permitted")
            self.mic_perm_label.setStyleSheet("color: #22c55e; font-size: 11px;")
        else:
            self.screen_perm_label.setText("🖥️ Screen Capture: Inactive")
            self.mic_perm_label.setText("🎤 Mic Permission: Inactive")
            self.screen_perm_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
            self.mic_perm_label.setStyleSheet("color: #94a3b8; font-size: 11px;")

    def start_monitoring(self) -> None:
        source_type = self.source_combo.currentData()
        self.consent.monitoring_authorized = True

        if source_type == CaptureSourceType.DEMO_STREAM:
            scenario_id = self.demo_combo.currentData()
            scenario = get_scenario_by_id(scenario_id) or DEMO_SCENARIOS[0]
            self.active_adapter = MockDemoStreamAdapter(scenario)
        elif source_type == CaptureSourceType.SCREEN_WINDOW:
            self.consent.screen_capture_authorized = True
            self.active_adapter = WindowScreenCaptureAdapter()
        elif source_type == CaptureSourceType.MICROPHONE:
            self.consent.microphone_authorized = True
            self.active_adapter = MicrophoneCaptureAdapter()
        elif source_type == CaptureSourceType.FILE_INPUT:
            file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Select Video or Transcript File", "", "Supported Files (*.mp4 *.avi *.mkv *.mov *.txt *.json *.wav)"
            )
            if not file_path:
                return
            if file_path.lower().endswith((".txt", ".json")):
                self.active_adapter = FileInputAdapter(transcript_path=file_path)
            else:
                adapter = FileInputAdapter(media_path=file_path)
                if not adapter.transcript_path:
                    from pathlib import Path as FilePath
                    text_input, ok = QtWidgets.QInputDialog.getMultiLineText(
                        self,
                        "Supply Video Transcript / Dialogue",
                        f"Selected video: {FilePath(file_path).name}\n\n"
                        "Digital arrest scams rely on verbal coercion (claims of CBI, court warrants, "
                        "money transfers, OTPs).\n\n"
                        "Please paste the spoken dialogue from this video to enable scam detection:",
                    )
                    if ok and text_input.strip():
                        adapter = FileInputAdapter(media_path=file_path, transcript_text=text_input.strip())
                self.active_adapter = adapter
        else:
            scenario = DEMO_SCENARIOS[0]
            self.active_adapter = MockDemoStreamAdapter(scenario)

        started = self.active_adapter.start_capture(consent_confirmed=True)
        if not started:
            QtWidgets.QMessageBox.warning(self, "Capture Error", "Failed to start authorized capture stream.")
            return

        self.is_monitoring = True
        self.session_id = f"sess_{QtCore.QDateTime.currentSecsSinceEpoch()}"
        self.storage.start_session(self.session_id, str(source_type))

        self.status_badge.setText("● MONITORING ACTIVE")
        self.status_badge.setStyleSheet(
            "background-color: #052e16; color: #22c55e; font-weight: bold; padding: 6px 14px; border-radius: 6px; border: 1px solid #16a34a;"
        )
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.source_combo.setEnabled(False)
        self.source_status_label.setText(f"Status: {self.active_adapter.get_status_message()}")

        # Poll capture every 1000ms
        self._timer.start(1000)

    def stop_monitoring(self) -> None:
        self._timer.stop()
        if self.active_adapter:
            self.active_adapter.stop_capture()
            self.active_adapter = None

        self.is_monitoring = False
        self.storage.end_session(self.session_id)

        self.status_badge.setText("● MONITORING STOPPED")
        self.status_badge.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; font-weight: bold; padding: 6px 14px; border-radius: 6px; border: 1px solid #334155;"
        )
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.source_combo.setEnabled(True)
        self.source_status_label.setText("Status: Stopped. Monitoring inactive.")

    def _poll_capture_stream(self) -> None:
        if not self.is_monitoring or not self.active_adapter:
            return

        data = self.active_adapter.read_latest()
        ctx = SessionContext(
            source_type=self.active_adapter.get_source_type(),
            duration_seconds=15.0,
            is_video_available=data.frame is not None,
            is_audio_available=data.audio is not None,
            is_transcript_available=bool(data.transcript_text),
        )
        # Dispatch inference to worker thread
        self.request_analysis.emit(data.transcript_text, data.frame, data.audio, ctx)

    def _run_selected_demo(self) -> None:
        scenario_id = self.demo_combo.currentData()
        scenario = get_scenario_by_id(scenario_id)
        if not scenario:
            return

        adapter = MockDemoStreamAdapter(scenario)
        adapter.start_capture(consent_confirmed=True)
        data = adapter.read_latest()
        adapter.stop_capture()

        ctx = SessionContext(
            source_type=CaptureSourceType.DEMO_STREAM,
            duration_seconds=30.0,
            is_video_available=True,
            is_audio_available=True,
            is_transcript_available=True,
        )
        self.request_analysis.emit(data.transcript_text, data.frame, data.audio, ctx)

    @QtCore.Slot(object)
    def _handle_detection_result(self, result: DetectionResult) -> None:
        # Update Risk visuals
        visuals = get_risk_visuals(result.risk_level)
        self.risk_badge.setText(visuals["badge"])
        self.risk_badge.setStyleSheet(
            f"background-color: {visuals['bg_color']}; color: {visuals['color']}; "
            f"font-size: 14px; font-weight: bold; padding: 8px 16px; border-radius: 6px; border: 1px solid {visuals['border']};"
        )
        self.score_progress.setValue(int(result.score * 100))
        self.explanation_label.setText(
            f"<b>Detector:</b> {result.detector_version} | "
            f"<b>Latency:</b> {result.processing_duration_ms:.1f}ms<br>"
            f"<b>Explanation:</b> {result.evidence_summary}"
        )

        # Record in local table
        row_pos = self.history_table.rowCount()
        self.history_table.insertRow(row_pos)
        self.history_table.setItem(row_pos, 0, QtWidgets.QTableWidgetItem(result.timestamp.split("T")[-1][:8]))
        self.history_table.setItem(row_pos, 1, QtWidgets.QTableWidgetItem(result.risk_level.value))
        self.history_table.setItem(row_pos, 2, QtWidgets.QTableWidgetItem(f"{result.score:.2f}"))
        self.history_table.setItem(row_pos, 3, QtWidgets.QTableWidgetItem(result.evidence_summary[:120]))
        self.history_table.scrollToBottom()

        # Record in SQLite if logging enabled
        self.storage.record_event(
            session_id=self.session_id,
            risk_level=result.risk_level.value,
            score=result.score,
            detector_version=result.detector_version,
            evidence_summary=result.evidence_summary,
            available_modalities=[m.value for m in result.available_modalities],
            recommended_action="; ".join(result.recommended_actions),
            is_inconclusive=result.is_inconclusive,
        )

        # Trigger Always-on-top Warning Overlay for HIGH and CRITICAL risks
        if result.should_alert_user or result.is_critical_escalation:
            self._trigger_warning_overlay(result)

    def _trigger_warning_overlay(self, result: DetectionResult) -> None:
        if self._active_overlay and self._active_overlay.isVisible():
            # If critical escalation, update active overlay
            self._active_overlay.close()

        self._active_overlay = WarningOverlayDialog(
            result=result,
            on_stop_monitoring=self.stop_monitoring,
            parent=self,
        )
        self._active_overlay.show()

    def _open_settings_dialog(self) -> None:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("VidArrestNet Settings & Local Privacy Policy")
        dlg.resize(600, 480)
        layout = QtWidgets.QVBoxLayout(dlg)

        # Privacy notice
        privacy_text = QtWidgets.QTextEdit()
        privacy_text.setReadOnly(True)
        privacy_text.setPlainText(PRIVACY_NOTICE_TEXT)
        layout.addWidget(QtWidgets.QLabel("Local Privacy & Consent Guarantees:"))
        layout.addWidget(privacy_text)

        # Logging toggle
        log_check = QtWidgets.QCheckBox("Enable Local SQLite Event Logging (Research Metadata Only)")
        log_check.setChecked(self.storage.enabled)
        layout.addWidget(log_check)

        # Clear history button
        btn_clear = QtWidgets.QPushButton("Clear Local Detection History")
        btn_clear.clicked.connect(lambda: (self.storage.clear_history(), self.history_table.setRowCount(0)))
        layout.addWidget(btn_clear)

        # Save/Close buttons
        btn_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        btn_box.accepted.connect(lambda: (self.storage.set_enabled(log_check.isChecked()), dlg.accept()))
        btn_box.rejected.connect(dlg.reject)
        layout.addWidget(btn_box)

        dlg.exec()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.stop_monitoring()
        self.thread.quit()
        self.thread.wait(2000)
        event.accept()
