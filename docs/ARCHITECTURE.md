# VidArrestNet Architecture Documentation

## 1. Overview & System Philosophy

**VidArrestNet** is a Windows-only multimodal deep learning framework and native desktop warning system designed to detect digital arrest scams and coercion tactics in video calls.

The core philosophy separates **explainable, deterministic threat detection** from **research deep learning architectures**:
- When trained multimodal weights are absent, the application runs on a transparent, verified **Rule-Based Explainable Engine** (`BaselineRuleDetector`), which evaluates conversational indicators, negation, and benign framing.
- The **Multimodal Fusion Classifier** (`MultimodalFusionNet`) provides a 480-dimensional input architecture combining visual, acoustic, semantic, and contextual metadata.
- An **Always-on-Top Warning Overlay** (`WarningOverlayDialog`) pops above video calls and third-party windows to alert the user during HIGH or CRITICAL threats without blocking or hijacking system calls.

---

## 2. Modality Branches & Feature Dimensions

```
   ┌────────────────────────────────────────────────────────┐
   │                  VidArrestNet Input                    │
   └───────────┬──────────────┬──────────────┬──────────────┘
               │              │              │
      [Visual Frames]  [Audio Buffer]   [Transcript]    [Context Metadata]
               │              │              │                  │
         5 FPS, 224x224   16 kHz mono     Normalized       Duration, Source,
         Color stats,     40 MFCCs,       Semantic Hash,   Indicator Density,
         Sobel edges      Energy, ZCR     7 Categories     Latency Signal
               │              │              │                  │
         Visual Branch  Acoustic Branch Semantic Branch Metadata Branch
            (256-D)        (128-D)         (64-D)             (32-D)
               └──────────────┬──────────────┴──────────────────┘
                              ▼
                 Concatenated Embedding (480-D)
                              ▼
                     Linear(480 -> 256) -> ReLU -> Dropout(0.4)
                              ▼
                     Linear(256 -> 128) -> ReLU -> Dropout(0.3)
                              ▼
                     Linear(128 -> 4)
                              ▼
                 [LOW, MODERATE, HIGH, CRITICAL]
```

### A. Visual Branch (256 Dimensions)
- **Target Rate**: 5 FPS sampling rate with spatial caching.
- **Pre-processing**: Resizes incoming frames to `224 × 224` with BGR normalization to `[0.0, 1.0]`.
- **Feature Extraction**:
  - Color channel statistics (mean, std, min, max across channels = 12 dims).
  - Spatial grid pooling (`4 × 4` grid across 3 channels = 48 dims).
  - Gradient / edge distribution via Sobel magnitude histograms (32 dims).
  - Motion / temporal difference across frame cache (32 dims).
  - Normalization: L2 normalized continuous vector.
- **Deepfake Interface**: Modular placeholder `DeepfakeAnalysisResult`. Deepfake detection alone is not treated as evidence of criminality, and appearance/facial features are never used for demographic stereotyping.

### B. Acoustic Branch (128 Dimensions)
- **Sample Rate**: 16 kHz mono.
- **Pre-processing**: Integer-to-float scaling and channel averaging.
- **Feature Extraction**:
  - Mel-Frequency Cepstral Coefficients (MFCC): 40 coefficients extracted using NumPy DCT-II and Mel filterbanks.
  - Mean MFCCs (40 dims) and Standard Deviation MFCCs (40 dims).
  - Acoustic energy and Zero Crossing Rate (ZCR).
  - Normalization: L2 normalized continuous vector.

### C. Semantic Transcript Branch (64 Dimensions)
- **Normalization**: Lowercase folding, whitespace reduction, and punctuation normalization.
- **Explainable Categories**:
  1. `DIGITAL_ARREST_CLAIM` (Weight: 0.95)
  2. `LAW_ENFORCEMENT_IMPERSONATION` (Weight: 0.85)
  3. `ARREST_LEGAL_THREAT` (Weight: 0.80)
  4. `FINANCIAL_PAYMENT_DEMAND` (Weight: 0.90)
  5. `CREDENTIAL_THEFT` (Weight: 0.95)
  6. `COERCION_ISOLATION_URGENCY` (Weight: 0.75)
  7. `REMOTE_ACCESS_REQUEST` (Weight: 0.85)
- **Negation & Quoted Speech**: Negation terms ("not an arrest", "fake CBI") and quoted speech ('"digital arrest"') cancel out threat accumulation.
- **Benign Framing Mitigation**: Recognizes educational, research, and public advisory framing ("webinar studying digital arrest scams") and discounts scores.

### D. Metadata Branch (32 Dimensions)
- Encodes lawful local contextual signals:
  - Modality availability flags (video, audio, transcript).
  - Capture source one-hot encoding.
  - Duration of session (scaled 0-3600 seconds).
  - Total indicator count and frequency per minute.
  - Latency signal.
- Strictly excludes remote caller IP tracking or location assumptions.

---

## 3. UI Threading & Background Worker

To prevent GUI freezes, inference is offloaded to a background `QtCore.QThread`:
1. `MainWindow` emits `request_analysis(transcript, frame, audio, ctx)`.
2. `AnalysisWorker` runs inside `QThread` and invokes `DetectionEngine.analyze(...)`.
3. `AnalysisWorker` emits `finished(DetectionResult)`.
4. `MainWindow._handle_detection_result` updates badges, tables, and conditionally opens `WarningOverlayDialog`.

---

## 4. Rate-Limiting & Alert Deduplication (`AlertRateLimiter`)

- **High/Critical Triggers**: Prominent warning overlay opens over other windows.
- **Cooldown**: Repeated warnings for the same ongoing threat are rate-limited (default 15s).
- **Escalation**: Escalation to CRITICAL or any increase in threat level triggers an alert immediately, overriding cooldown.
- **Never Suppress Critical**: Acknowledging a previous alert does NOT suppress subsequent critical detections.
