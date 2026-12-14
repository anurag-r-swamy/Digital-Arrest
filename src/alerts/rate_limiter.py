"""Alert rate-limiting and escalation management."""

from __future__ import annotations

import time
from typing import Tuple

from src.config import RiskCategory


class AlertRateLimiter:
    """Manages rate-limiting and deduplication of desktop warnings."""

    SEVERITY_ORDER = {
        RiskCategory.INCONCLUSIVE: 0,
        RiskCategory.LOW: 1,
        RiskCategory.MODERATE: 2,
        RiskCategory.HIGH: 3,
        RiskCategory.CRITICAL: 4,
    }

    def __init__(self, cooldown_seconds: float = 15.0):
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_time: float = 0.0
        self.last_alert_level: RiskCategory = RiskCategory.LOW
        self.last_evidence_hash: int = 0

    def should_trigger_alert(self, current_risk: RiskCategory, current_evidence: str) -> Tuple[bool, bool]:
        """Returns (should_alert, is_critical_escalation)."""
        if not current_risk.is_actionable:
            return False, False

        now = time.time()
        curr_severity = self.SEVERITY_ORDER.get(current_risk, 0)
        last_severity = self.SEVERITY_ORDER.get(self.last_alert_level, 0)
        evidence_hash = hash(current_evidence)

        # Rule 1: Escalation to CRITICAL is never suppressed
        if current_risk == RiskCategory.CRITICAL and self.last_alert_level != RiskCategory.CRITICAL:
            self.last_alert_time = now
            self.last_alert_level = current_risk
            self.last_evidence_hash = evidence_hash
            return True, True

        # Rule 2: Any escalation in severity triggers immediately
        if curr_severity > last_severity:
            self.last_alert_time = now
            self.last_alert_level = current_risk
            self.last_evidence_hash = evidence_hash
            return True, False

        # Rule 3: Rate-limit repeated alerts
        if (now - self.last_alert_time) >= self.cooldown_seconds:
            self.last_alert_time = now
            self.last_alert_level = current_risk
            self.last_evidence_hash = evidence_hash
            return True, False

        return False, False

    def reset(self) -> None:
        self.last_alert_time = 0.0
        self.last_alert_level = RiskCategory.LOW
        self.last_evidence_hash = 0
