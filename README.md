# VidArrestNet: Multimodal Deep Learning for Digital Arrest Scam Detection

A production-oriented Windows desktop application and CLI suite implementing **multimodal deep learning**, **offline speech transcription**, and **dual audio/video emotion recognition** to detect digital arrest scams during live video calls and in uploaded video recordings.

> **Production ML Guarantee:** VidArrestNet does not use synthetic demos, simulated alerts, mock detectors, or hardcoded predictions. Every prediction comes from verified trained PyTorch checkpoints (`models/*/model.pt`) evaluated on held-out test splits. If weights are absent, the system reports `TRAINING_REQUIRED` and disables prediction for that model.

---

## 1. End-to-End System Architecture & Working Flow

VidArrestNet processes live Windows screen/microphone streams or uploaded video files (`MP4`, `MOV`, `AVI`, `MKV`, `WEBM`) through parallel modality pipelines, offline ASR transcription, emotion classifiers, and a late-fusion neural network:

```
                   ┌────────────────────────────────────────────┐
                   │   Live Call Capture OR Uploaded Video      │
                   │ (WindowCaptureService / MediaExtractor/PyAV)│
                   └─────────────────────┬──────────────────────┘
                                         │
          ┌──────────────────────────────┼──────────────────────────────┐
          ▼                              ▼                              ▼
 ┌──────────────────┐           ┌──────────────────┐           ┌──────────────────┐
 │ Video Pipeline   │           │ Audio Pipeline   │           │ Transcript Pipe  │
 │ 5 FPS Sampling   │           │ 16 kHz Mono PCM  │           │ Faster-Whisper   │
 │ 16×(3×224×224)   │           │ 64-Bin Log-Mel   │           │ (tiny, int8 ASR) │
 │ ImageNet Norm    │           │ Spectrogram      │           │ OR User Text /   │
 └────────┬─────────┘           └────────┬─────────┘           │ Skip Transcript  │
          │                              │                     └────────┬─────────┘
          ├──────────────┐               ├──────────────┐               │
          ▼              ▼               ▼              ▼               ▼
 ┌───────────────┐ ┌───────────┐ ┌───────────────┐ ┌───────────┐ ┌───────────────┐
 │ Video Scam    │ │ Video     │ │ Audio Scam    │ │ Indian    │ │ Transcript    │
 │ MobileNetV3   │ │ Emotion   │ │ 3-Block 2D CNN│ │ Vocal     │ │ Transformer   │
 │ + Bi-GRU      │ │ Classifier│ │ + Dense Proj  │ │ Emotion   │ │ Encoder       │
 │ (128-D Emb)   │ │ (4 Emo)   │ │ (128-D Emb)   │ │ (4 Emo)   │ │ (128-D Emb)   │
 └───────┬───────┘ └─────┬─────┘ └───────┬───────┘ └─────┬─────┘ └───────┬───────┘
         │               │               │               │               │
         └───────────────┼───────────────┴───────────────┼───────────────┘
                         │                               │
                         ▼                               ▼
          ┌───────────────────────────────────┐   ┌───────────────────────────────┐
          │   Multimodal Fusion Classifier    │   │ Vocal & Video Emotion Output  │
          │ 387-D [v_emb, a_emb, t_emb, mask] │   │ Calm/Neutral, Distressed/Sad, │
          │ 3-Layer Masked MLP + Softmax      │   │ Urgent/Fearful, Angry/Coercive│
          └─────────────────┬─────────────────┘   └───────────────────────────────┘
                            ▼
          Risk Category: [Low, Moderate, High, Critical] + Confidence %
                            │
                            ▼
          ┌───────────────────────────────────┐
          │ AlertRateLimiter & Escalation     │
          │ Always-on-Top Warning Overlay     │
          │ (PySide6 Qt.WindowStaysOnTopHint) │
          └───────────────────────────────────┘
```

### How the Pipeline Operates at Runtime
1. **Media Ingestion**:
   - **Uploaded Video**: `MediaExtractor` (`src/capture/media_extractor.py`) uses **PyAV (`av`)** to demux video frames (up to 16 frames sampled uniformly) and resample the audio track to 16 kHz mono PCM without requiring an external `ffmpeg.exe` binary.
   - **Live Video Call**: `WindowCaptureService` and `MicrophoneCaptureService` capture authorized screen regions and microphone buffers every 2 seconds.
2. **Automatic Offline Transcription (or Skip Option)**:
   - `SpeechTranscriber` (`src/preprocessing/speech_transcriber.py`) runs **Faster-Whisper (`tiny`, `int8` on CPU / `float16` on CUDA)** with Voice Activity Detection (`vad_filter=True`) whenever no manual transcript is provided.
   - In the Desktop UI, users can supply/auto-load a companion transcript, let Faster-Whisper transcribe automatically, or check **"Skip Transcript (Analyze Video & Audio Only)"** to bypass the transcript modality.
3. **Missing-Modality Masking**:
   - If any modality is unavailable or skipped (e.g., silent video or skipped transcript), `MultimodalFusionClassifier` zeroes out that modality's 128-D embedding and sets its bit in the 3-D presence mask `[has_v, has_a, has_t]` to `0.0` instead of fabricating scores.
4. **Rate-Limited Desktop Warning Overlay**:
   - When `High` or `Critical` risk is detected, `AlertRateLimiter` prevents alert fatigue while triggering an always-on-top PySide6 dialog (`WarningOverlayDialog`) with actionable anti-fraud guidance (including India's `1930` cybercrime helpline).

---

## 2. Models, Algorithms, Layers & Activation Functions

All neural networks are trained with **AdamW** optimizer and **CrossEntropyLoss**, using **session-grouped train/val/test splitting (`70% / 15% / 15%`)** (`src/data/splitters.py`) to prevent data leakage across clips from the same recording/session.

### Model 1: Video Scam Classifier (`src/training/video_model.py`)
- **Architecture**: `VideoScamClassifier` (CNN + Bidirectional Recurrent Network)
- **Input Tensor**: `(B, 16, 3, 224, 224)` RGB frames normalized with ImageNet mean/std
- **Backbone & Layers**:
  - `MobileNetV3-Small` convolutional feature extractor (576 output channels, internal `ReLU` and `Hardswish` activations + Squeeze-and-Excitation)
  - `AdaptiveAvgPool2d((1, 1))` → `Linear(576, 128)` → `BatchNorm1d(128)` → **`ReLU`**
  - Bidirectional `GRU(input_size=128, hidden_size=64, bidirectional=True)` (uses internal **`Sigmoid`** update/reset gates and **`Tanh`** candidate activations)
  - Mean temporal pooling across 16 frames → 128-D visual embedding
  - Classification head: `Dropout(0.3)` → `Linear(128, 4)` → **`Softmax`** (at inference)
- **Hyperparameters**: `lr=1e-4`, `batch_size=8`, `epochs=10`, `fps=5`

### Model 2: Audio Scam Classifier (`src/training/audio_model.py`)
- **Architecture**: `AudioScamClassifier` (3-Block 2D CNN over Time-Frequency Spectrograms)
- **Preprocessing Algorithm**: Resamples audio to 16 kHz mono (padded/truncated to 5.0 s), computes STFT (`n_fft=1024`, `hop_length=512`) and 64-band **Log-Mel Spectrogram** `(B, 1, 64, T)`
- **Layers & Activations**:
  - Conv Block 1: `Conv2d(1 → 32, 3×3, pad=1)` → `BatchNorm2d(32)` → **`ReLU`** → `MaxPool2d(2, 2)`
  - Conv Block 2: `Conv2d(32 → 64, 3×3, pad=1)` → `BatchNorm2d(64)` → **`ReLU`** → `MaxPool2d(2, 2)`
  - Conv Block 3: `Conv2d(64 → 128, 3×3, pad=1)` → `BatchNorm2d(128)` → **`ReLU`** → `AdaptiveAvgPool2d((4, 4))`
  - Projection: `Linear(2048, 128)` → `BatchNorm1d(128)` → **`ReLU`** (128-D acoustic embedding)
  - Classification head: `Dropout(0.3)` → `Linear(128, 4)` → **`Softmax`** (at inference)
- **Hyperparameters**: `lr=1e-3`, `batch_size=16`, `epochs=10`

### Model 3: Speech Transcript Classifier (`src/training/transcript_model.py`)
- **Architecture**: `TranscriptScamClassifier` (Transformer Encoder + Masked Average Pooling)
- **Preprocessing Algorithm**: Word-level tokenization (`vocab_size=5000`, `max_length=128`) + regex lexical indicator extraction (police/CBI/ED impersonation, arrest/warrant threats, financial coercion, OTP/UPI requests, secrecy/isolation demands)
- **Layers & Activations**:
  - `Embedding(5000, 128, padding_idx=0)` scaled by $\sqrt{128}$ + Sinusoidal `PositionalEncoding`
  - 2-layer `TransformerEncoder` (`d_model=128`, `nhead=4`, `dim_feedforward=256`, `dropout=0.2`, Multi-Head Self-Attention with **`Softmax`** attention weights and **`ReLU`** feed-forward activations)
  - Masked average pooling ignoring padding tokens
  - Projection: `Linear(128, 128)` → `LayerNorm(128)` → **`ReLU`** (128-D semantic embedding)
  - Classification head: `Dropout(0.3)` → `Linear(128, 4)` → **`Softmax`** (at inference)
- **Hyperparameters**: `lr=1e-3`, `batch_size=16`, `epochs=15`

### Model 4: Multimodal Fusion Classifier (`src/fusion/fusion_model.py`)
- **Architecture**: `MultimodalFusionClassifier` (Missing-Modality Masked Late-Fusion MLP)
- **Input**: Concatenation of masked embeddings and 3-bit presence mask: `[v_emb ⊙ m_v, a_emb ⊙ m_a, t_emb ⊙ m_t, m_v, m_a, m_t]` (dimension `128 + 128 + 128 + 3 = 387`)
- **Layers & Activations**:
  - `Linear(387, 256)` → `BatchNorm1d(256)` → **`ReLU`** → `Dropout(0.3)`
  - `Linear(256, 128)` → `BatchNorm1d(128)` → **`ReLU`** → `Dropout(0.3)`
  - `Linear(128, 4)` → **`Softmax`** (risk probabilities over `Low`, `Moderate`, `High`, `Critical`)
- **Hyperparameters**: `lr=1e-3`, `batch_size=16`, `epochs=20`

### Model 5 & Model 6: Dual Emotion Classifiers (`src/training/emotion_trainer.py`)
Both emotion models classify into 4 canonical emotion states: **`Calm / Neutral`**, **`Distressed / Sad`**, **`Urgent / Fearful`**, **`Angry / Coercive`**.
- **Indian Vocal Emotion Classifier (`IndianAudioEmotionClassifier`)**: Uses the 3-block 2D CNN + Log-Mel Spectrogram architecture (`models/emotion_audio/model.pt`).
- **Video Emotion Classifier (`VideoEmotionClassifier`)**: Uses the MobileNetV3-Small + Bi-GRU temporal architecture (`models/emotion_video/model.pt`).

### Speech-to-Text Engine (`src/preprocessing/speech_transcriber.py`)
- **Algorithm**: `Faster-Whisper` (`tiny` CTranslate2 Transformer Encoder-Decoder ASR with `int8` quantization on CPU and Silero VAD filtering).

---

## 3. Real Online Datasets & Held-Out Evaluation Metrics

All models were trained on real publicly available Indian and emotion datasets (no synthetic data):

| Modality / Model | Real Datasets Used | Total Samples | Held-Out Test Samples | Test Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Transcript Scam** (`transcript`) | `chinna887/Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset`, `GitanjaliRodage/RakshakAI` (`digital_arrest.csv`), `karanverma19/Indian_Multilingual_Scam_Message_Dataset`, `anmolshrivastav/scam-ham-india`, `Yash1072006/hinglish-scam-text-dataset`, `google/fleurs` (`hi_in`) | **6,761** | 1,013 | **94.08%** | **87.33%** |
| **Audio Scam** (`audio`) | `RakshakTeam/emospeech-dataset-v1` (`House` + `Roads`: `calm`, `fearful`, `angry`), `humyn-labs/Indian-Emotional-Speech-Corpus`, `google/fleurs` (`hi_in`) | **464** | 72 | **70.83%** | **61.07%** |
| **Indian Vocal Emotion** (`emotion_audio`) | Same **464** Indian emotional speech WAVs mapped to 4 emotion classes | **464** | 72 | **56.94%** | **50.17%** |
| **Video Scam** (`video`) | `UniDataPro/video-emotion-recognition-dataset` (`.MOV` clips) | **18** | 4 | **25.00%** | **10.00%** |
| **Video Emotion** (`emotion_video`) | `UniDataPro/video-emotion-recognition-dataset` (`.MOV` clips) | **18** | 3 | **33.33%** | **12.50%** |
| **Multimodal Fusion** (`fusion`) | Aligned Indian speech/text/video samples | **202** | 31 | **74.19%** | **53.09%** |

> *Note:* Large public video-call datasets specifically for Indian digital arrest scams are restricted due to PII/privacy laws. The 18-clip `.MOV` dataset provides real non-synthetic visual data; adding more labeled `.mp4`/`.mov` recordings into `datasets/video/` and retraining `video`, `emotion_video`, and `fusion` will directly improve visual accuracy.

---

## 4. Directory Structure

```
VidArrestNet/
├── datasets/
│   ├── video/           # manifest.json + emotion_videos/*.MOV
│   ├── audio/           # manifest.json + indian_emospeech/ + indian_emotion_segs/ + indian_fleurs_hi/
│   ├── transcripts/     # manifest.json (6,761 Indian Hinglish/Hindi/English samples)
│   ├── multimodal/      # manifest.json (202 aligned multimodal samples)
│   ├── emotion_audio/   # manifest.json (464 Indian vocal emotion samples)
│   └── emotion_video/   # manifest.json (18 video emotion samples)
├── models/
│   ├── video/           # model.pt, evaluation.json, metadata.json
│   ├── audio/           # model.pt, evaluation.json, metadata.json
│   ├── transcript/      # model.pt, vocab.json, evaluation.json, metadata.json
│   ├── fusion/          # model.pt, evaluation.json, metadata.json
│   ├── emotion_audio/   # model.pt, evaluation.json, metadata.json
│   └── emotion_video/   # model.pt, evaluation.json, metadata.json
├── src/
│   ├── data/            # DatasetValidator, DatasetScanner, split_dataset_grouped, PyTorch Datasets
│   ├── preprocessing/   # VideoProcessor, AudioProcessor, TextProcessor, SpeechTranscriber
│   ├── training/        # VideoScamClassifier, AudioScamClassifier, TranscriptScamClassifier, trainers, evaluator
│   ├── fusion/          # MultimodalFusionClassifier
│   ├── capture/         # MediaExtractor (PyAV), WindowCaptureService, MicrophoneCaptureService
│   ├── inference/       # VidArrestNetPipeline, ModelReadinessManager
│   ├── alerts/          # AlertRateLimiter, WarningOverlayDialog
│   ├── ui/              # 6-tab PySide6 Windows Desktop GUI
│   ├── config.py        # Central dataclasses, RiskCategory, ModelType, EMOTION_LABELS
│   └── cli.py           # Production CLI
├── tests/               # 16 automated pytest checks
├── requirements.txt
└── README.md
```

---

## 5. Installation & Setup on Windows

### Prerequisites
- Windows 10 or Windows 11 (64-bit)
- Python 3.11 (or compatible Python 3.10+)

### Setup Virtual Environment
```powershell
cd d:\multi
uv venv .venv --python 3.11
uv pip install -r requirements.txt --python .venv\Scripts\python.exe
```

---

## 6. CLI & Desktop Application Usage

### Launch Desktop Application
```powershell
.venv\Scripts\python.exe -m src.ui.main_window
```
**Application Tabs:**
1. **Live Call Analysis**: Real-time screen/mic capture, automatic Faster-Whisper transcription, live risk badge, confidence bar, and always-on-top warning overlay.
2. **Upload Recording Analysis**: Analyze `.mp4`/`.mov`/`.avi`/`.mkv`/`.webm` recordings, view auto-transcribed dialogue (or check **Skip Transcript**), and inspect **Final Fusion Risk**, **Detected Vocal Emotion**, **Detected Video Emotion**, and matched evidence.
3. **Model Readiness & Status**: Inspect weights, versions, and test accuracy/F1 for all trained models.
4. **Dataset Management**: Scan `datasets/` folders, validate manifests, and generate starter templates.
5. **Training Studio**: Train models from the UI with live epoch loss updates.
6. **History & Settings**: Timestamped analysis audit log.

### CLI Commands
```powershell
# Check model readiness & test metrics
.venv\Scripts\python.exe -m src.cli status

# Scan and validate all dataset manifests
.venv\Scripts\python.exe -m src.cli scan-datasets

# Train any model
.venv\Scripts\python.exe -m src.cli train --model transcript
.venv\Scripts\python.exe -m src.cli train --model audio
.venv\Scripts\python.exe -m src.cli train --model video
.venv\Scripts\python.exe -m src.cli train --model fusion
.venv\Scripts\python.exe -m src.cli train --model emotion_audio
.venv\Scripts\python.exe -m src.cli train --model emotion_video

# Run end-to-end prediction on a video recording (auto-transcribes audio if no --transcript is passed)
.venv\Scripts\python.exe -m src.cli predict-video --file datasets\video\emotion_videos\001_camA_S1_angry.MOV
```

---

## 7. Automated Verification Suite

```powershell
.venv\Scripts\python.exe -m pytest tests -v
```
Verifies manifest validation, missing-file detection, session-grouped splitting, video/audio/text preprocessing, PyTorch tensor shapes and missing-modality masks, real training workflows, untrained-state rejection, alert rate-limiting/escalation, and PySide6 UI components (**16 passed**).
