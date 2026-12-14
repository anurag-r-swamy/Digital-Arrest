"""Command-line interface for VidArrestNet diagnostics, demos, and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vidarrestnet import __version__
from vidarrestnet.config import default_config
from vidarrestnet.demo.scenarios import DEMO_SCENARIOS, get_scenario_by_id
from vidarrestnet.dataset.evaluation import ModelEvaluator
from vidarrestnet.models.engine import DetectionEngine


def cmd_status() -> None:
    print(f"VidArrestNet Diagnostic Status [v{__version__}]")
    print("-" * 50)
    print(ModelEvaluator.get_hardware_summary())
    try:
        import torch
        print(f"PyTorch: {torch.__version__} (CUDA Available: {torch.cuda.is_available()})")
    except ImportError:
        print("PyTorch: Not installed")

    try:
        import cv2
        print(f"OpenCV: {cv2.__version__}")
    except ImportError:
        print("OpenCV: Not installed")

    try:
        import PySide6
        print(f"PySide6: {PySide6.__version__}")
    except ImportError:
        print("PySide6: Not installed")


def cmd_demo(scenario_id: Optional[str]) -> None:
    engine = DetectionEngine(default_config)
    scenarios = [get_scenario_by_id(scenario_id)] if scenario_id else DEMO_SCENARIOS

    print(f"\nRunning VidArrestNet Demo Scenarios ({len(scenarios)} total):\n")
    for s in scenarios:
        if not s:
            continue
        print("=" * 60)
        print(f"Scenario: {s.title}")
        print(f"Expected: {s.expected_risk.value}")
        print(f"Transcript: \"{s.transcript[:100]}...\"")
        res = engine.analyze(transcript_text=s.transcript)
        print(f"Detected: {res.risk_level.value} (Score: {res.score:.2f})")
        print(f"Detector: {res.detector_version} ({res.processing_duration_ms:.2f} ms)")
        print(f"Evidence: {res.evidence_summary}")
        print(f"Should Alert Overlay: {res.should_alert_user}")
        print("Recommended Actions:")
        for act in res.recommended_actions[:2]:
            print(f"  • {act}")


def cmd_eval_text(text: str) -> None:
    engine = DetectionEngine(default_config)
    res = engine.analyze(transcript_text=text)
    print(json.dumps(
        {
            "risk_level": res.risk_level.value,
            "score": res.score,
            "detector": res.detector_version,
            "evidence": res.evidence_summary,
            "latency_ms": res.processing_duration_ms,
            "should_alert": res.should_alert_user,
            "recommended_actions": res.recommended_actions,
        },
        indent=2,
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description="VidArrestNet Command Line Tool")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("status", help="Check hardware and dependency status")

    demo_p = subparsers.add_parser("demo", help="Run synthetic demo scenarios")
    demo_p.add_argument("--scenario", type=str, default=None, help="Scenario ID (optional)")

    eval_p = subparsers.add_parser("eval-text", help="Analyze custom text")
    eval_p.add_argument("--text", type=str, required=True, help="Text to analyze")

    args = parser.parse_args()

    if args.command == "status":
        cmd_status()
    elif args.command == "demo":
        cmd_demo(args.scenario)
    elif args.command == "eval-text":
        cmd_eval_text(args.text)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
