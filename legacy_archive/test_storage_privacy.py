"""Unit tests for SQLite storage, privacy controls, and sensitive data redaction."""

from pathlib import Path
import pytest

from vidarrestnet.storage.db import StorageManager
from vidarrestnet.storage.privacy import redact_sensitive_text


def test_redact_sensitive_text():
    raw = "My card is 4111 2222 3333 4444 and my otp: 987654 and phone 987-654-3210."
    redacted = redact_sensitive_text(raw)
    assert "4111" not in redacted
    assert "[REDACTED_CARD_NUMBER]" in redacted
    assert "[REDACTED_CREDENTIAL]" in redacted


def test_storage_disabled_by_default(tmp_path: Path):
    db_file = tmp_path / "test.db"
    storage = StorageManager(db_file, enabled=False)

    # When disabled, recording events does not write to disk
    event_id = storage.record_event(
        session_id="sess_1",
        risk_level="HIGH",
        score=0.85,
        detector_version="v1.0",
        evidence_summary="Test evidence",
        available_modalities=["transcript"],
        recommended_action="Pause call",
    )
    assert event_id is None
    assert len(storage.get_recent_events()) == 0


def test_storage_enabled_and_clear_history(tmp_path: Path):
    db_file = tmp_path / "test_active.db"
    storage = StorageManager(db_file, enabled=True)

    storage.start_session("sess_100", "demo")
    event_id = storage.record_event(
        session_id="sess_100",
        risk_level="CRITICAL",
        score=0.92,
        detector_version="v1.0",
        evidence_summary="OTP requested: 123456",
        available_modalities=["transcript", "audio"],
        recommended_action="Do not disclose OTP",
    )
    assert event_id is not None

    events = storage.get_recent_events()
    assert len(events) == 1
    assert events[0].risk_level == "CRITICAL"
    assert "123456" not in events[0].evidence_summary  # Redacted!

    cleared = storage.clear_history()
    assert cleared is True
    assert len(storage.get_recent_events()) == 0
