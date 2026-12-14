"""Command line interface for VidArrestNet model training, dataset scanning, and prediction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src import __version__
from src.capture.media_extractor import MediaExtractor
from src.config import app_config
from src.data.dataset_scanner import DatasetScanner
from src.inference.pipeline import VidArrestNetPipeline
from src.inference.readiness import ModelReadinessManager
from src.training.audio_trainer import train_audio_model
from src.training.fusion_trainer import train_fusion_model
from src.training.transcript_trainer import train_transcript_model
from src.training.video_trainer import train_video_model


def cmd_status() -> None:
    print(f"\n=======================================================")
    print(f" VidArrestNet v{__version__} — Model Status & Prediction Readiness")
    print(f"=======================================================")
    readiness = ModelReadinessManager.check_all_readiness()
    for name, r in readiness.items():
        status_symbol = "READY" if r.is_ready else "NOT READY"
        acc_str = f"{r.test_accuracy:.2%}" if r.test_accuracy is not None else "N/A"
        f1_str = f"{r.test_macro_f1:.2%}" if r.test_macro_f1 is not None else "N/A"
        print(f"  • {r.model_name:<12} | Status: {status_symbol:<10} | Weights: {str(r.weights_exist):<5} | Acc: {acc_str:<7} | F1: {f1_str:<7}")
        if not r.is_ready:
            print(f"    └── Notes: {r.notes}")
    print("=======================================================\n")


def cmd_scan_datasets() -> None:
    print(f"\n=======================================================")
    print(f" VidArrestNet — Dataset Discovery & Validation Inventory")
    print(f"=======================================================")
    scanner = DatasetScanner()
    inv = scanner.scan_all()
    for name, item in inv.items():
        print(f"  • Modality: {item.modality.capitalize():<12} | Status: {item.status:<18} | Valid Samples: {item.valid_samples}")
        print(f"    Path: {item.manifest_path}")
        if item.errors:
            for err in item.errors[:3]:
                print(f"    └── [ERROR] {err}")
    print("=======================================================\n")


def cmd_train(model_name: str) -> None:
    m = model_name.lower()
    print(f"\nInitiating training for {m.capitalize()} Model...")
    try:
        if m == "video":
            res = train_video_model()
        elif m == "audio":
            res = train_audio_model()
        elif m == "transcript":
            res = train_transcript_model()
        elif m == "fusion":
            res = train_fusion_model()
        elif m == "emotion_audio":
            from src.training.emotion_trainer import train_emotion_audio_model
            res = train_emotion_audio_model()
        elif m == "emotion_video":
            from src.training.emotion_trainer import train_emotion_video_model
            res = train_emotion_video_model()
        else:
            print(f"Unknown model type '{model_name}'. Choose from: video, audio, transcript, fusion.")
            return

        print(f"\nTraining completed successfully for {m.capitalize()} Model!")
        print(json.dumps(res.get("evaluation", {}), indent=2))
    except Exception as e:
        print(f"\nTraining failed: {e}")


def cmd_predict(video_path: str, transcript: Optional[str]) -> None:
    path = Path(video_path)
    if not path.exists():
        print(f"File not found: {video_path}")
        return

    print(f"\nAnalyzing video recording: {video_path}")
    frames = MediaExtractor.extract_video_frames(path, max_frames=16)
    audio = MediaExtractor.extract_audio_16k(path)
    t_text = transcript or MediaExtractor.find_companion_transcript(path)

    pipeline = VidArrestNetPipeline()
    res = pipeline.analyze(
        video_frames=frames,
        audio_buffer=audio,
        transcript_text=t_text,
        source="Uploaded recording",
    )

    print("\n" + "=" * 60)
    print("ANALYSIS RESULTS")
    print("=" * 60)
    print(f"Risk Status:            {res.final_risk_category.value.upper()}")
    print(f"Prediction Score:       {res.final_scam_prob:.2f} ({res.final_scam_prob * 100:.1f}%)" if res.final_scam_prob is not None else "Prediction Score:       N/A")
    print(f"Confidence:             {res.final_confidence_pct:.1f}%" if res.final_confidence_pct is not None else "Confidence:             N/A")
    emo_str = f"{res.detected_emotion} ({res.emotion_confidence_pct:.1f}%)" if res.emotion_confidence_pct is not None else res.detected_emotion
    v_emo_str = f"{res.detected_video_emotion} ({res.video_emotion_confidence_pct:.1f}%)" if res.video_emotion_confidence_pct is not None else res.detected_video_emotion
    print(f"Vocal Emotion:          {emo_str}")
    print(f"Video Emotion:          {v_emo_str}")
    print(f"Prediction Latency:     {res.processing_duration_ms:.1f} ms")
    print("=" * 60)


def cmd_template(modality: str) -> None:
    target = app_config.datasets_dir / (modality if modality != "transcript" else "transcripts") / "manifest.json"
    DatasetScanner.generate_manifest_template(modality, target)
    print(f"Generated sample manifest template for '{modality}' at: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="VidArrestNet Production CLI")
    sub = parser.add_subparsers(dest="subcommand")

    sub.add_parser("status", help="Check model weights and prediction readiness")
    sub.add_parser("scan-datasets", help="Scan and validate dataset folders")

    train_p = sub.add_parser("train", help="Train a specific model")
    train_p.add_argument("--model", type=str, required=True, choices=["video", "audio", "transcript", "fusion", "emotion_audio", "emotion_video"])

    pred_p = sub.add_parser("predict-video", help="Run prediction on an uploaded video recording")
    pred_p.add_argument("--file", type=str, required=True, help="Path to video file")
    pred_p.add_argument("--transcript", type=str, default=None, help="Optional dialogue text")

    tmpl_p = sub.add_parser("generate-template", help="Generate sample manifest.json template")
    tmpl_p.add_argument("--modality", type=str, required=True, choices=["video", "audio", "transcript", "multimodal"])

    args = parser.parse_args()

    if args.subcommand == "status":
        cmd_status()
    elif args.subcommand == "scan-datasets":
        cmd_scan_datasets()
    elif args.subcommand == "train":
        cmd_train(args.model)
    elif args.subcommand == "predict-video":
        cmd_predict(args.file, args.transcript)
    elif args.subcommand == "generate-template":
        cmd_template(args.modality)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
