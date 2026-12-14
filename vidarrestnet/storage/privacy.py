"""Privacy controls, consent management, and data protection for VidArrestNet."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


PRIVACY_NOTICE_TEXT = """
VidArrestNet Privacy & Consent Notice (Windows Local-Only):

1. Local-Only Execution:
   - VidArrestNet is designed to process authorized call data strictly on your local device.
   - No audio, video, transcript, or personal data is transmitted to external cloud servers.

2. Explicit Authorization:
   - VidArrestNet only captures audio, window, or file input that you explicitly authorize.
   - It does not secretly inject into applications, record keystrokes, or intercept network traffic.

3. Minimal Local Storage:
   - Event logging is DISABLED by default.
   - When enabled for research purposes, only non-identifying detection metadata (timestamp, risk score, matched categories, detector version) is stored in a local SQLite database.
   - Raw video, audio, and personal conversation transcripts are NOT stored unless you explicitly enable research media capture.

4. Data Retention & Control:
   - You can review, export, or permanently delete your local detection history at any time through the application interface.
"""


@dataclass
class PrivacyConsent:
    monitoring_authorized: bool = False
    screen_capture_authorized: bool = False
    microphone_authorized: bool = False
    allow_metadata_logging: bool = False
    allow_raw_media_storage: bool = False


# Regex patterns for redacting sensitive PII/financial credentials before any local logging
_CARD_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
_OTP_PATTERN = re.compile(r"\b(otp|code|pin|password|upi pin)\b([^0-9\n]{1,25})([0-9a-zA-Z]{4,8})\b", re.IGNORECASE)
_PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")


def redact_sensitive_text(text: str) -> str:
    """Redact numbers, OTPs, credentials, and potential phone numbers before logging."""
    if not text:
        return ""
    redacted = _CARD_PATTERN.sub("[REDACTED_CARD_NUMBER]", text)
    redacted = _OTP_PATTERN.sub(r"\1\2[REDACTED_CREDENTIAL]", redacted)
    redacted = _PHONE_PATTERN.sub("[REDACTED_PHONE]", redacted)
    return redacted
