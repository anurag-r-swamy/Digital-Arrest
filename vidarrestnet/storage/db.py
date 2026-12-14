"""Local SQLite metadata store for VidArrestNet session history."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from vidarrestnet.config import RiskLevel
from vidarrestnet.storage.privacy import redact_sensitive_text

logger = logging.getLogger("vidarrestnet.storage")


@dataclass
class DetectionRecord:
    id: Optional[int]
    session_id: str
    timestamp: str
    risk_level: str
    score: float
    detector_version: str
    evidence_summary: str
    available_modalities: str
    recommended_action: str
    is_inconclusive: int


class StorageManager:
    """Manages local SQLite database operations with strict privacy guardrails."""

    def __init__(self, db_path: Path, enabled: bool = False):
        self.db_path = Path(db_path)
        self.enabled = enabled
        self._initialized = False
        if self.enabled:
            self._init_db()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if self.enabled and not self._initialized:
            self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        start_time TEXT NOT NULL,
                        end_time TEXT,
                        source_type TEXT NOT NULL,
                        total_events INTEGER DEFAULT 0,
                        max_risk_level TEXT DEFAULT 'LOW'
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS detection_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        risk_level TEXT NOT NULL,
                        score REAL NOT NULL,
                        detector_version TEXT NOT NULL,
                        evidence_summary TEXT,
                        available_modalities TEXT,
                        recommended_action TEXT,
                        is_inconclusive INTEGER DEFAULT 0,
                        FOREIGN KEY (session_id) REFERENCES sessions (session_id) ON DELETE CASCADE
                    )
                    """
                )
                conn.commit()
                self._initialized = True
                logger.info(f"Initialized local database at {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize SQLite database: {e}")
            self._initialized = False

    def start_session(self, session_id: str, source_type: str) -> None:
        if not self.enabled:
            return
        try:
            now = datetime.utcnow().isoformat()
            with self._get_connection() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO sessions (session_id, start_time, source_type) VALUES (?, ?, ?)",
                    (session_id, now, source_type),
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to record session start: {e}")

    def end_session(self, session_id: str, max_risk: str = "LOW") -> None:
        if not self.enabled:
            return
        try:
            now = datetime.utcnow().isoformat()
            with self._get_connection() as conn:
                conn.execute(
                    "UPDATE sessions SET end_time = ?, max_risk_level = ? WHERE session_id = ?",
                    (now, max_risk, session_id),
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to record session end: {e}")

    def record_event(
        self,
        session_id: str,
        risk_level: str,
        score: float,
        detector_version: str,
        evidence_summary: str,
        available_modalities: List[str],
        recommended_action: str,
        is_inconclusive: bool = False,
    ) -> Optional[int]:
        if not self.enabled:
            return None
        try:
            now = datetime.utcnow().isoformat()
            clean_evidence = redact_sensitive_text(evidence_summary)
            modalities_str = ",".join(available_modalities)

            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO detection_events (
                        session_id, timestamp, risk_level, score, detector_version,
                        evidence_summary, available_modalities, recommended_action, is_inconclusive
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        now,
                        risk_level,
                        float(score),
                        detector_version,
                        clean_evidence,
                        modalities_str,
                        recommended_action,
                        1 if is_inconclusive else 0,
                    ),
                )
                event_id = cursor.lastrowid
                cursor.execute(
                    "UPDATE sessions SET total_events = total_events + 1 WHERE session_id = ?",
                    (session_id,),
                )
                conn.commit()
                return event_id
        except Exception as e:
            logger.error(f"Failed to record detection event: {e}")
            return None

    def get_recent_events(self, limit: int = 50) -> List[DetectionRecord]:
        if not self.enabled:
            return []
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT id, session_id, timestamp, risk_level, score, detector_version,
                           evidence_summary, available_modalities, recommended_action, is_inconclusive
                    FROM detection_events
                    ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                )
                rows = cursor.fetchall()
                return [
                    DetectionRecord(
                        id=row["id"],
                        session_id=row["session_id"],
                        timestamp=row["timestamp"],
                        risk_level=row["risk_level"],
                        score=row["score"],
                        detector_version=row["detector_version"],
                        evidence_summary=row["evidence_summary"],
                        available_modalities=row["available_modalities"],
                        recommended_action=row["recommended_action"],
                        is_inconclusive=row["is_inconclusive"],
                    )
                    for row in rows
                ]
        except Exception as e:
            logger.error(f"Failed to query recent events: {e}")
            return []

    def clear_history(self) -> bool:
        if not self.enabled:
            return True
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM detection_events")
                conn.execute("DELETE FROM sessions")
                conn.commit()
            logger.info("Cleared local detection history.")
            return True
        except Exception as e:
            logger.error(f"Failed to clear history: {e}")
            return False
