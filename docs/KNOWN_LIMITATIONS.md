# VidArrestNet Known Limitations & Research Boundaries

## 1. Scope and Deployment Limitations
- **Windows Only**: This milestone is implemented strictly for Windows 10/11 desktop environments using PySide6. Android, macOS, and Linux mobile/desktop packages are not part of this release.
- **Local Prototype**: The system does not transmit data to external services. Detection relies exclusively on locally running models and rule engines.

## 2. Calling Application Integrations
- **No Automatic Universal Call Detection**: Capturing a window or screen area does NOT automatically prove that a live video call is taking place or that a specific third-party client (Zoom, Teams, WhatsApp, Skype) is active. The application clearly discloses this limitation in the interface and status logs.
- **No Process Injection**: VidArrestNet does not inject DLLs into third-party video call applications or decrypt private TLS network streams. It reads strictly from user-authorized screen buffers, microphone input, or user-supplied files.

## 3. Deep Learning Weights & Datasets
- **Zero Automatic Downloads**: In strict compliance with research guidelines, VidArrestNet does not automatically download external datasets or multi-gigabyte pretrained model weights.
- **Explainable Rule-Based Default**: Until the user trains or provides weights for `MultimodalFusionNet`, the application runs on the verified `BaselineRuleDetector`. Heuristic scores are never misrepresented as calibrated probabilities.
- **Deepfake Analyzer Stub**: The deepfake visual interface is a modular placeholder. Deepfake confidence scores require user-provided trained weights. A deepfake result alone does not indicate fraud.

## 4. Hardware and Acoustic Capture Fallback
- **Direct Sound Loopback**: Direct WASAPI system-audio loopback requires specialized audio drivers (e.g. Virtual Audio Cable or PyAudio/sounddevice WASAPI loopback support). In standard environments, VidArrestNet provides microphone capture, user file input, and the built-in synthetic streaming adapter as safe fallbacks.
- **GPU Acceleration**: PyTorch runs in CPU mode when NVIDIA CUDA drivers or compatible GPUs are absent. Latency measurements reflect host CPU performance.

## 5. False Alarm and Evasion Boundaries
- **Sophisticated Multilingual Evasion**: The baseline semantic detector currently targets English-language coercion tactics and recognized Indian jurisdictional terms (CBI, ED, Cyber Crime, UPI PIN, RBI). Dialect-heavy or non-English digital arrest scams require training multilingual semantic models.
- **Contextual Nuance**: While negation and benign awareness framing (e.g., webinars, educational discussions) are mitigated, novel conversational patterns may produce moderate suspicion flags that require user verification.
