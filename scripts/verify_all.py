"""Comprehensive self-verification script for VidArrestNet."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vidarrestnet import __version__
from vidarrestnet.config import default_config
from vidarrestnet.demo.scenarios import DEMO_SCENARIOS, generate_synthetic_media
from vidarrestnet.models.engine import DetectionEngine


def run_tests() -> bool:
    print("\n[1/4] Running automated test suites via pytest...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-v"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    return result.returncode == 0


def verify_engine() -> bool:
    print("\n[2/4] Verifying unified DetectionEngine with synthetic scenarios...")
    engine = DetectionEngine(default_config)
    all_ok = True

    for s in DEMO_SCENARIOS:
        frame, audio = generate_synthetic_media(s)
        t0 = time.time()
        res = engine.analyze(
            transcript_text=s.transcript,
            video_frame=frame,
            audio_buffer=audio,
        )
        duration_ms = (time.time() - t0) * 1000.0

        print(
            f"  • {s.title[:35]:<35} | Detected: {res.risk_level.value:<10} | "
            f"Score: {res.score:.2f} | Latency: {duration_ms:.1f}ms"
        )
        if res.is_inconclusive and s.transcript:
            all_ok = False

    return all_ok


def verify_directories() -> bool:
    print("\n[3/4] Verifying local dataset and model directories...")
    default_config.ensure_directories()
    expected = [
        Path("data/datasets/raw"),
        Path("data/datasets/processed"),
        Path("data/datasets/labels"),
        Path("data/models/checkpoints"),
        Path("data/models/exported"),
        Path("data/logs"),
        Path("data/evaluation"),
    ]
    for p in expected:
        if not p.exists():
            print(f"  Missing directory: {p}")
            return False
        print(f"  Checked: {p}")
    return True


def verify_gui_components() -> bool:
    print("\n[4/4] Verifying PySide6 GUI component instantiation...")
    try:
        from PySide6 import QtWidgets
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["--platform", "offscreen"])
        from vidarrestnet.ui.main_window import MainWindow
        from vidarrestnet.ui.overlay import WarningOverlayDialog
        from vidarrestnet.models.engine import DetectionResult
        from vidarrestnet.config import RiskLevel

        win = MainWindow(default_config)
        sample_res = DetectionResult(
            risk_level=RiskLevel.HIGH,
            score=0.88,
            is_probability=False,
            evidence_summary="Test Warning Overlay verification",
            matched_indicators=[],
            available_modalities=[],
            missing_modalities=[],
            detector_version="TestDetector",
            processing_duration_ms=2.0,
            recommended_actions=["Test Action"],
            timestamp="2026-11-18T00:00:00",
            is_inconclusive=False,
            should_alert_user=True,
        )
        overlay = WarningOverlayDialog(sample_res)
        win.close()
        overlay.close()
        print("  Main window & warning overlay initialized and closed cleanly.")
        return True
    except Exception as e:
        print(f"  GUI verification error: {e}")
        return False


def main() -> int:
    print("=" * 65)
    print(f" VidArrestNet v{__version__} — Comprehensive Verification Suite")
    print("=" * 65)

    d_ok = verify_directories()
    e_ok = verify_engine()
    t_ok = run_tests()
    g_ok = verify_gui_components()

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY:")
    print(f"  • Directories Check:       {'PASSED' if d_ok else 'FAILED'}")
    print(f"  • Detection Engine Check:  {'PASSED' if e_ok else 'FAILED'}")
    print(f"  • GUI Components Check:    {'PASSED' if g_ok else 'FAILED'}")
    print(f"  • Automated Pytest Suites: {'PASSED' if t_ok else 'FAILED'}")
    print("=" * 65)

    if d_ok and e_ok and g_ok and t_ok:
        print("\nAll verifications succeeded! VidArrestNet prototype is fully ready.\n")
        return 0
    else:
        print("\nOne or more verification checks failed.\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
