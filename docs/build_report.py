from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

doc = Document()

for sec in doc.sections:
    sec.top_margin = Inches(0.9)
    sec.bottom_margin = Inches(0.9)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)

style_normal = doc.styles["Normal"]
style_normal.font.name = "Calibri"
style_normal.font.size = Pt(11)


def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.name = "Calibri"
        r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    return h


def add_para(text, bold_prefix=None, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        r1 = p.add_run(bold_prefix)
        r1.bold = True
    p.add_run(text)
    return p


def add_bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        r1 = p.add_run(bold_prefix)
        r1.bold = True
    p.add_run(text)
    return p


def add_table(headers, rows):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for p in hdr[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
    for r_idx, row in enumerate(rows):
        cells = tbl.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row):
            cells[c_idx].text = str(val)
            for p in cells[c_idx].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
    doc.add_paragraph()


def add_screenshot(path, caption, width=6.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(path, width=Inches(width))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cp.add_run(caption)
    cr.italic = True
    cr.font.size = Pt(9.5)
    cr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


# ==================== COVER PAGE ====================
for _ in range(3):
    doc.add_paragraph()
p_dept = doc.add_paragraph()
p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p_dept.add_run("DEPARTMENT OF MASTER OF COMPUTER APPLICATIONS")
r.bold = True
r.font.size = Pt(14)
r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)

p_sub = doc.add_paragraph()
p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p_sub.add_run("Minor Project (MCA461P) – Phase-2 Project Report")
r.bold = True
r.font.size = Pt(12)

doc.add_paragraph()
p_title = doc.add_paragraph()
p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p_title.add_run("VidArrestNet: Multimodal Deep Learning for Digital Arrest Scam Detection")
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

doc.add_paragraph()
p_stu = doc.add_paragraph()
p_stu.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p_stu.add_run("Submitted by:\n[Student Name]\n[USN]")
r.font.size = Pt(12)

doc.add_paragraph()
p_guide = doc.add_paragraph()
p_guide.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p_guide.add_run("Under the Guidance of:\n[Internal Guide Name]\n[Designation & Affiliation]")
r.font.size = Pt(12)

doc.add_page_break()

# ==================== ABSTRACT ====================
add_heading("Abstract", level=1)
add_para(
    "Digital arrest scams have emerged as a severe cyber-extortion threat in India, where fraudsters impersonate "
    "law enforcement officials (CBI, ED, Narcotics Control Bureau, or Cyber Crime Police) over live video calls to "
    "coerce victims into transferring money under threats of immediate arrest. Existing defenses rely primarily on "
    "post-incident reporting or brittle keyword filters that fail when audio, visual cues, or multilingual Hinglish "
    "dialogue are involved. VidArrestNet is a production-oriented, 100% offline Windows desktop application and CLI "
    "framework that combines multimodal deep learning (Video, Audio, Speech Transcript, and Masked Late-Fusion), "
    "automatic speech-to-text transcription (Faster-Whisper), and dual audio/video emotion recognition to detect "
    "coercive scam interactions in real time and warn the user via an always-on-top desktop overlay. Trained and "
    "evaluated on real Indian cyber-scam, Hinglish, Hindi speech, and emotional expression datasets, the system "
    "achieves 94.08% accuracy (87.33% macro F1) on Indian transcripts, 70.83% accuracy on Indian audio, and 74.19% "
    "accuracy on multimodal fusion, with all 16 automated verification tests passing."
)

# ==================== 1. INTRODUCTION ====================
add_heading("1. Introduction", level=1)
add_heading("1.1 Background", level=2)
add_para(
    "In a digital arrest scam, attackers initiate unsolicited voice or video calls pretending to be government "
    "authorities. Victims are falsely accused of money laundering, illegal parcels, or Aadhaar misuse, instructed "
    "never to disconnect the video call, and coerced into paying security deposits or sharing OTPs/UPI credentials. "
    "Because the attack unfolds across spoken language, vocal stress/aggression, and video presence simultaneously, "
    "a multimodal defense is essential."
)
add_heading("1.2 Problem Statement", level=2)
add_para(
    "Users on Windows desktop video-calling platforms lack a real-time, privacy-preserving tool capable of analyzing "
    "live call audio, video frames, and spoken dialogue locally without relying on cloud APIs, hardcoded rules, or "
    "synthetic demo outputs."
)
add_heading("1.3 Objectives", level=2)
add_bullet("Build four independent trainable PyTorch models (Video, Audio, Transcript, and Multimodal Fusion) with strict checkpoint readiness verification.")
add_bullet("Integrate automatic offline speech-to-text transcription (Faster-Whisper) with an explicit option to supply or skip transcripts.")
add_bullet("Incorporate dual Vocal Emotion and Video Emotion recognition across Calm/Neutral, Distressed/Sad, Urgent/Fearful, and Angry/Coercive states.")
add_bullet("Train all models on real, publicly available Indian cyber-scam, Hindi/Hinglish, and emotion recognition datasets.")
add_bullet("Deliver a native 6-tab PySide6 Windows desktop application featuring an always-on-top warning overlay and anti-fraud guidance.")

# ==================== 2. ABOUT THE PROJECT ====================
add_heading("2. About the Project & Literature Context", level=1)
add_para(
    "Traditional anti-fraud systems focus on SMS/email spam filtering or static caller-ID blacklists. Academic "
    "approaches often evaluate single modalities in isolation (such as text-only BERT classifiers or audio-only "
    "robocall detectors) or depend on cloud LLM APIs that introduce privacy risks and network latency during live "
    "calls. VidArrestNet addresses these gaps by executing all preprocessing, transcription, feature extraction, "
    "emotion classification, and multimodal fusion locally on the user's Windows machine, while explicitly handling "
    "missing modalities through a learned 3-bit presence mask rather than fabricating inputs."
)

# ==================== 3. REQUIREMENTS ====================
add_heading("3. System Requirements Specification", level=1)
add_heading("3.1 Functional Requirements", level=2)
add_bullet("Ingest live Windows screen/microphone streams or uploaded recordings (.mp4, .mov, .avi, .mkv, .webm) using PyAV.")
add_bullet("Automatically transcribe spoken audio via Faster-Whisper when no companion transcript is supplied, or skip transcription when requested.")
add_bullet("Run independent Video, Audio, Transcript, Fusion, Vocal Emotion, and Video Emotion PyTorch models.")
add_bullet("Validate dataset manifests on disk, prevent data leakage via session-grouped splitting, and train models via GUI or CLI.")
add_bullet("Trigger an always-on-top PySide6 Warning Overlay for High and Critical risk detections with rate limiting.")

add_heading("3.2 Non-Functional Requirements", level=2)
add_bullet("Low Latency: CPU inference completes in ~12.4 ms (Transcript), ~81–104 ms (Audio/Emotion), and ~178–438 ms (Video).")
add_bullet("Offline Privacy: Zero external API calls during inference; all weights and Faster-Whisper models run locally.")
add_bullet("Safety & Honesty: Untrained models are flagged TRAINING_REQUIRED and disabled; inconclusive inputs are never labeled safe.")

add_heading("3.3 Hardware & Software Requirements", level=2)
add_table(
    ["Category", "Specification"],
    [
        ["Operating System", "Windows 10 / Windows 11 (64-bit)"],
        ["Processor & RAM", "x64 Multi-core CPU (Intel/AMD), minimum 8 GB RAM (CUDA GPU optional)"],
        ["Python Environment", "Python 3.11.18 (.venv managed via uv)"],
        ["Deep Learning & ASR", "PyTorch 2.15, Torchvision 0.29, Faster-Whisper 1.2.1 (CTranslate2)"],
        ["Media & UI", "PyAV (av 18.1), OpenCV 5.1, Pillow 13.0, NumPy 2.4, PySide6 6.12"],
        ["Testing & Docs", "pytest 9.2, python-pptx 1.0, python-docx 1.2"],
    ],
)

# ==================== 4. SYSTEM ARCHITECTURE ====================
add_heading("4. System Architecture & Working", level=1)
add_para("VidArrestNet follows a modular, multi-stage pipeline:")
add_bullet("Media Ingestion (src/capture/): MediaExtractor demuxes up to 16 uniformly sampled RGB video frames and a 16 kHz mono PCM audio buffer using PyAV. Live monitoring captures authorized screen regions and microphone audio every 2 seconds.", "Stage 1 – ")
add_bullet("Preprocessing & ASR (src/preprocessing/): VideoProcessor resizes frames to 224x224 with ImageNet normalization. AudioProcessor computes 64-band Log-Mel Spectrograms (STFT n_fft=1024, hop=512). SpeechTranscriber runs Faster-Whisper (tiny, int8) with Silero VAD unless skipped.", "Stage 2 – ")
add_bullet("Parallel Modality & Emotion Inference (src/training/): Independent PyTorch models extract 128-D embeddings and class logits for Video, Audio, and Transcript, while dedicated Audio Emotion and Video Emotion models classify emotional tone.", "Stage 3 – ")
add_bullet("Masked Multimodal Fusion (src/fusion/): MultimodalFusionClassifier zeroes out any unavailable modality embedding and concatenates the 3-bit presence mask [has_v, has_a, has_t] into a 387-D vector.", "Stage 4 – ")
add_bullet("Rate-Limited Warning Overlay (src/alerts/): AlertRateLimiter prevents alert fatigue and launches WarningOverlayDialog (Qt.WindowStaysOnTopHint) with India 1930 cybercrime helpline instructions.", "Stage 5 – ")

# ==================== 5. DATASETS & PREPROCESSING ====================
add_heading("5. Datasets & Preprocessing", level=1)
add_para(
    "All datasets were sourced from public Hugging Face and GitHub repositories, validated via DatasetValidator "
    "(checking physical file existence and valid labels), and split using split_dataset_grouped (70% train, 15% "
    "validation, 15% test grouped by session_id to prevent data leakage)."
)
add_table(
    ["Dataset / Modality", "Real Online Sources", "Samples", "Class Distribution"],
    [
        ["Transcripts", "Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset, RakshakAI, Indian_Multilingual_Scam_Message_Dataset, scam-ham-india, hinglish-scam-text-dataset, FLEURS hi_in", "6,761", "Low: 4,507 | Mod: 1,000 | High: 890 | Crit: 364"],
        ["Audio & Vocal Emotion", "RakshakTeam/emospeech-dataset-v1 (House + Roads), Indian-Emotional-Speech-Corpus, FLEURS hi_in", "464", "Low/Calm: 176 | High/Fear: 136 | Crit/Angry: 136 | Mod/Sad: 16"],
        ["Video & Video Emotion", "UniDataPro/video-emotion-recognition-dataset (.MOV)", "18", "Low: 6 | Mod: 6 | High: 4 | Crit: 2"],
        ["Multimodal Fusion", "Aligned Indian speech/text/video records", "202", "Low: 142 | Mod: 22 | High: 20 | Crit: 18"],
    ],
)

# ==================== 6. MODELS, ALGORITHMS & ACTIVATIONS ====================
add_heading("6. Models, Algorithms & Activation Functions", level=1)
add_table(
    ["Model Class", "Architecture & Layers", "Activation Functions", "Optimizer / Loss"],
    [
        ["VideoScamClassifier & VideoEmotionClassifier", "MobileNetV3-Small -> AdaptiveAvgPool2d -> Linear(576->128) + BN1d -> Bi-GRU(64x2) -> Mean Pool -> Dropout(0.3) -> Linear(128->4)", "ReLU, Hardswish (MobileNetV3), Sigmoid & Tanh (GRU gates), Softmax (output)", "AdamW (lr=1e-4) / CrossEntropyLoss"],
        ["AudioScamClassifier & IndianAudioEmotionClassifier", "64-bin Log-Mel -> 3x [Conv2d + BN2d + MaxPool2d] -> AdaptiveAvgPool2d(4x4) -> Linear(2048->128) + BN1d -> Dropout(0.3) -> Linear(128->4)", "ReLU (hidden blocks & projection), Softmax (output)", "AdamW (lr=1e-3) / CrossEntropyLoss"],
        ["TranscriptScamClassifier", "Embedding(5000x128) + Sinusoidal PositionalEncoding -> 2-layer TransformerEncoder (4 heads, FFN=256) -> Masked Avg Pool -> LayerNorm -> Linear(128->4)", "Softmax (Self-Attention), ReLU (FFN & projection), Softmax (output)", "AdamW (lr=1e-3) / CrossEntropyLoss"],
        ["MultimodalFusionClassifier", "Masked Concat(387-D) -> Linear(387->256)+BN1d+Dropout -> Linear(256->128)+BN1d+Dropout -> Linear(128->4)", "ReLU (hidden MLP layers), Softmax (output)", "AdamW (lr=1e-3) / CrossEntropyLoss"],
        ["SpeechTranscriber", "Faster-Whisper (tiny, CTranslate2 int8) + Silero VAD", "GELU / Softmax (Whisper Transformer)", "Pretrained Offline ASR"],
    ],
)

# ==================== 7. SYSTEM DESIGN & IMPLEMENTATION ====================
add_heading("7. System Design & Implementation", level=1)
add_para("The codebase is organized cleanly under src/ with strict separation of concerns:")
add_bullet("src/config.py: Central dataclasses (VideoModelConfig, AudioModelConfig, TranscriptModelConfig, FusionModelConfig), RiskCategory, ModelType, and EMOTION_LABELS.")
add_bullet("src/data/: DatasetValidator, DatasetScanner, split_dataset_grouped, and PyTorch Dataset loaders.")
add_bullet("src/training/ & src/fusion/: TrainerBase, ModelEvaluator, video_trainer, audio_trainer, transcript_trainer, fusion_trainer, and emotion_trainer.")
add_bullet("src/inference/: ModelReadinessManager and VidArrestNetPipeline.")
add_bullet("src/ui/main_window.py & src/cli.py: 6-tab PySide6 Windows Desktop Application and production CLI.")

# ==================== 8. RESULTS, TESTING & DEMO SCREENSHOTS ====================
add_heading("8. Experimental Results, Testing & Demo Screenshots", level=1)
add_heading("8.1 Held-Out Test Evaluation Metrics", level=2)
add_table(
    ["Model", "Test Samples", "Test Accuracy", "Macro F1", "Avg Latency"],
    [
        ["TranscriptScamClassifier", "1,013", "94.08%", "87.33%", "12.44 ms"],
        ["AudioScamClassifier", "72", "70.83%", "61.07%", "104.52 ms"],
        ["IndianAudioEmotionClassifier", "72", "56.94%", "50.17%", "78.23 ms"],
        ["MultimodalFusionClassifier", "31", "74.19%", "53.09%", "< 5 ms"],
        ["VideoScamClassifier", "4", "25.00%", "10.00%", "438.21 ms"],
        ["VideoEmotionClassifier", "3", "33.33%", "12.50%", "178.46 ms"],
    ],
)

add_heading("8.2 Automated Test Verification & CLI Demo", level=2)
add_para(
    "Running `.venv\\Scripts\\python.exe -m pytest tests -v` passes all 16 automated tests (validating manifest schemas, "
    "session-grouped splitting, preprocessing shapes, model tensor dimensions, untrained-state rejection, training workflows, "
    "alert rate limiting, and PySide6 UI components). End-to-end CLI verification on 001_camA_S1_angry.MOV produced: "
    "Final Risk Category = MODERATE (42.8% confidence), Detected Vocal Emotion = Calm / Neutral (99.7%), "
    "Detected Video Emotion = Calm / Neutral (26.5%), in 2,784.5 ms (including Faster-Whisper audio check)."
)

add_heading("8.3 Application Screenshots", level=2)
add_screenshot("docs/screenshots/tab1_live_analysis.png", "Figure 1: Live Call Analysis Tab (Screen/Microphone Capture & Real-Time Risk Gauge)")
add_screenshot("docs/screenshots/tab2_upload_analysis.png", "Figure 2: Upload Recording Analysis Tab showing real prediction, Skip Transcript toggle, Vocal & Video Emotion")
add_screenshot("docs/screenshots/tab3_model_status.png", "Figure 3: Model Readiness & Status Tab showing all trained checkpoints READY with held-out metrics")
add_screenshot("docs/screenshots/tab4_dataset_management.png", "Figure 4: Dataset Management Tab showing validated Indian datasets (READY_FOR_TRAINING)")
add_screenshot("docs/screenshots/tab5_training_studio.png", "Figure 5: Training Studio Tab for local PyTorch model training")
add_screenshot("docs/screenshots/warning_overlay.png", "Figure 6: Always-on-Top Critical Scam Warning Overlay with India 1930 Helpline Guidance", width=4.8)

# ==================== 9. LIMITATIONS & FUTURE SCOPE ====================
add_heading("9. Limitations & Future Scope", level=1)
add_bullet("Video Dataset Size: Publicly available video-call scam/emotion datasets are limited due to PII/privacy restrictions (18 .MOV clips currently). Collecting larger anonymized Indian video-call datasets will significantly boost VideoScamClassifier and VideoEmotionClassifier accuracy.")
add_bullet("CPU Execution Latency: Running MobileNetV3-Small + Faster-Whisper on CPU takes ~2.7 seconds per uploaded clip; CUDA GPU acceleration reduces this to sub-second latency.")
add_bullet("Future Scope: Whisper-small/medium multilingual Hinglish ASR fine-tuning, PyInstaller standalone Windows .exe packaging, and live WebRTC/virtual-camera integration.")

# ==================== 10. CONCLUSION ====================
add_heading("10. Conclusion", level=1)
add_para(
    "VidArrestNet demonstrates a complete, honest, and privacy-preserving Windows desktop system for detecting "
    "digital arrest scams across video, audio, and spoken dialogue. By eliminating synthetic/mock outputs, integrating "
    "offline Faster-Whisper transcription with an optional skip-transcript workflow, adding dual vocal/video emotion "
    "recognition, and training on real Indian cyber-scam and emotional speech datasets, the system delivers actionable "
    "real-time protection to Windows users."
)

# ==================== REFERENCES ====================
add_heading("References", level=1)
refs = [
    "[1] PyTorch & Torchvision (MobileNetV3-Small, TransformerEncoder, GRU): https://pytorch.org",
    "[2] SYSTRAN Faster-Whisper (CTranslate2 Offline ASR): https://github.com/SYSTRAN/faster-whisper",
    "[3] PyAV (FFmpeg Python Bindings) & PySide6 (Qt for Python): https://pyav.org, https://doc.qt.io/qtforpython-6",
    "[4] chinna887/Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset: https://huggingface.co/datasets/chinna887/Indian_Cyber_Scam_PhoneCall_Hinglish_Dataset",
    "[5] GitanjaliRodage/RakshakAI (digital_arrest.csv): https://github.com/GitanjaliRodage/RakshakAI",
    "[6] Indian Multilingual Scam, Scam-Ham India & Hinglish Scam Datasets (Hugging Face)",
    "[7] humyn-labs/Indian-Emotional-Speech-Corpus: https://huggingface.co/datasets/humyn-labs/Indian-Emotional-Speech-Corpus",
    "[8] RakshakTeam/emospeech-dataset-v1: https://github.com/RakshakTeam/emospeech-dataset-v1",
    "[9] Google FLEURS (hi_in) & UniDataPro/video-emotion-recognition-dataset (Hugging Face)",
]
for rf in refs:
    add_para(rf, space_after=3)

doc.save("VidArrestNet_Project_Report.docx")
print("Successfully generated VidArrestNet_Project_Report.docx!")
