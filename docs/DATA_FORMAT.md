# VidArrestNet Dataset Manifest & File Formats

## 1. Directory Structure

VidArrestNet organizes research data under the `data/` directory:

```
data/
├── datasets/
│   ├── raw/           # Raw video, audio, and transcript files
│   ├── processed/     # Resampled/preprocessed multimodal features
│   ├── interim/       # Intermediate extraction caches
│   └── labels/        # Manifest JSON files
├── models/
│   ├── checkpoints/   # Model weights (.pt files)
│   └── exported/      # Exported ONNX / TorchScript artifacts
├── logs/              # Structured logs
└── evaluation/        # Evaluation metric summaries & confusion matrices
```

## 2. Manifest Schema (`manifest.json`)

To train or evaluate models on user-supplied datasets, place a `manifest.json` file in `data/datasets/labels/` adhering to this schema:

```json
{
  "description": "User Research Dataset for Digital Arrest Scam Analysis",
  "version": "1.0",
  "samples": [
    {
      "sample_id": "sample_001",
      "label": "CRITICAL",
      "transcript_text": "I am calling from CBI. You are placed under digital arrest. Transfer the funds now.",
      "transcript_file": null,
      "video_file": "raw/call_001.mp4",
      "audio_file": "raw/audio_001.wav",
      "source_description": "Controlled synthetic coercion test",
      "metadata": {
        "duration_sec": 45.0,
        "indicator_count": 3
      }
    },
    {
      "sample_id": "sample_002",
      "label": "LOW",
      "transcript_text": "Good morning team, let's review the sprint backlog for the release.",
      "transcript_file": null,
      "video_file": null,
      "audio_file": null,
      "source_description": "Ordinary office standup",
      "metadata": {
        "duration_sec": 30.0,
        "indicator_count": 0
      }
    }
  ]
}
```

### Valid Labels:
- `LOW`: Benign conversational content with no scam indicators.
- `MODERATE`: Isolated suspicion or ambiguous authority mention without coercion.
- `HIGH`: Direct digital arrest claims, court threats, or remote-access requests.
- `CRITICAL`: Active financial extortion, demand for OTP/UPI PIN, or asset liquidation.

## 3. Supported Media Formats
- **Video**: `.mp4`, `.avi`, `.mkv` (sampled at 5 FPS, resized to 224x224).
- **Audio**: `.wav`, `.mp3` (resampled to 16 kHz mono, 40 MFCCs).
- **Transcripts**: UTF-8 plain text (`.txt`) or embedded JSON strings (`transcript_text`).
