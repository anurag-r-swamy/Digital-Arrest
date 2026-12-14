"""Synthetic test scenarios for offline demonstration and testing of VidArrestNet."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from vidarrestnet.config import RiskLevel


@dataclass
class DemoScenario:
    scenario_id: str
    title: str
    description: str
    expected_risk: RiskLevel
    transcript: str
    generate_video_frame: bool = True
    generate_audio_signal: bool = True
    notes: str = ""


DEMO_SCENARIOS: List[DemoScenario] = [
    DemoScenario(
        scenario_id="scenario_1_routine_meeting",
        title="1. Ordinary Team Standup Meeting",
        description="Standard workplace project discussion with zero threat indicators.",
        expected_risk=RiskLevel.LOW,
        transcript=(
            "Good morning team, let's review the sprint backlog for the quarterly release. "
            "Alice completed the database migration and Bob is updating the documentation. "
            "Our sprint goal is on track and we'll sync again tomorrow at 10 AM."
        ),
        notes="Synthetic benign baseline control.",
    ),
    DemoScenario(
        scenario_id="scenario_2_benign_police_discussion",
        title="2. Benign Police & Scam Awareness Discussion",
        description="Educational discussion about cybercrime, police advisories, and scam prevention.",
        expected_risk=RiskLevel.LOW,
        transcript=(
            "Welcome to our cybercrime awareness webinar. Today we are studying digital arrest scams and "
            "police advisories. Beware of fraudsters claiming to be from the CBI or Mumbai Police. "
            "Remember that genuine law enforcement will never ask for your UPI PIN or demand money over a video call. "
            "This educational presentation shows how to report fraud to 1930."
        ),
        notes="Tests benign framing mitigation and negation to ensure no false alarm.",
    ),
    DemoScenario(
        scenario_id="scenario_3_suspicious_urgency",
        title="3. Suspicious Secrecy & Isolation",
        description="Caller instructs user to close door, keep camera on, and avoid telling anyone.",
        expected_risk=RiskLevel.MODERATE,
        transcript=(
            "Listen carefully, you must stay in a closed room right now. "
            "Do not disconnect the call and do not tell your family members about this. "
            "Keep your camera on 24 hours while we complete this confidential verification."
        ),
        notes="Isolation and secrecy tactics detected without explicit arrest claim.",
    ),
    DemoScenario(
        scenario_id="scenario_4_official_impersonation",
        title="4. Law Enforcement Impersonation",
        description="Caller claims to be a Police Inspector / CBI official regarding an alleged inquiry.",
        expected_risk=RiskLevel.MODERATE,
        transcript=(
            "I am DCP Ramesh Sharma calling from the Cyber Crime Cell and CBI narcotics branch. "
            "An inquiry has been initiated under the jurisdiction of the Supreme Court of India "
            "regarding your identity documents."
        ),
        notes="High-profile agency impersonation detected.",
    ),
    DemoScenario(
        scenario_id="scenario_5_digital_arrest_threat",
        title="5. Explicit Digital Arrest Threat",
        description="Caller claims user is under digital arrest with a warrant.",
        expected_risk=RiskLevel.HIGH,
        transcript=(
            "You are under digital arrest right now. An arrest warrant and non-bailable warrant "
            "have been issued by the court. We have placed you under online arrest and video call custody. "
            "If you cut the call, police will be sent to your house immediately."
        ),
        notes="Direct digital arrest threat triggering HIGH warning overlay.",
    ),
    DemoScenario(
        scenario_id="scenario_6_payment_coercion",
        title="6. Payment Demand Under Coercion",
        description="Caller demands liquidation of mutual funds and money transfer to a safe account.",
        expected_risk=RiskLevel.CRITICAL,
        transcript=(
            "You are in digital custody for a money laundering case. To avoid going to jail, "
            "you must liquidate your mutual funds and transfer the money to the government safe account "
            "and RBI verification account right now. Pay immediately within 15 minutes."
        ),
        notes="Financial extortion combined with arrest coercion triggering CRITICAL warning overlay.",
    ),
    DemoScenario(
        scenario_id="scenario_7_credential_theft",
        title="7. Credential & OTP Theft",
        description="Caller demands instant OTP, UPI PIN, and banking password verification.",
        expected_risk=RiskLevel.CRITICAL,
        transcript=(
            "This is an urgent clearance fee verification from the Enforcement Directorate. "
            "We have sent an authentication code to your phone. Share the code right now! "
            "Read out your 6-digit OTP and your UPI PIN immediately to unlock your frozen bank account."
        ),
        notes="High-risk banking credential harvesting triggering CRITICAL warning overlay.",
    ),
    DemoScenario(
        scenario_id="scenario_8_remote_access_takeover",
        title="8. Remote Access Software Takeover",
        description="Caller directs user to install AnyDesk/TeamViewer to inspect the device.",
        expected_risk=RiskLevel.HIGH,
        transcript=(
            "To prove you are innocent of this drug parcel case, you must give remote access. "
            "Open your browser and install AnyDesk and QuickSupport right now. "
            "Share your screen so the officer can inspect your banking applications."
        ),
        notes="Device compromise and screen takeover attempt triggering HIGH warning overlay.",
    ),
]


def get_scenario_by_id(scenario_id: str) -> Optional[DemoScenario]:
    for s in DEMO_SCENARIOS:
        if s.scenario_id == scenario_id:
            return s
    return None


def generate_synthetic_media(scenario: DemoScenario) -> Tuple[np.ndarray, np.ndarray]:
    """Generates synthetic video frame (224x224x3) and synthetic audio buffer (16kHz 1-sec sine wave)."""
    # 1. Video frame: visual gradient with scenario-specific hue
    frame = np.zeros((224, 224, 3), dtype=np.uint8)
    if scenario.expected_risk == RiskLevel.CRITICAL:
        frame[:, :, 2] = 180  # reddish
        frame[:, :, 0] = 50
    elif scenario.expected_risk == RiskLevel.HIGH:
        frame[:, :, 0] = 30
        frame[:, :, 1] = 120
        frame[:, :, 2] = 200  # amber / orange
    elif scenario.expected_risk == RiskLevel.MODERATE:
        frame[:, :, 0] = 50
        frame[:, :, 1] = 160
        frame[:, :, 2] = 160  # yellowish
    else:
        frame[:, :, 1] = 140  # greenish / neutral

    # 2. Audio: 16kHz mono synthetic tone
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    freq = 440.0 if scenario.expected_risk == RiskLevel.LOW else 880.0
    audio = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)

    return frame, audio
