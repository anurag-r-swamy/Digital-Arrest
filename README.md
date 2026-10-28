# Multimodal Deep Learning System for Identifying Digital Arrest Scams

An on-device, research-oriented pipeline that combines acoustic, semantic, and visual evidence to estimate digital-arrest scam risk during a consented video call or from a local video file.

## Safety and privacy

Use only consented or synthetic recordings. Inference is designed to be offline: model weights and assets must be present locally before starting the application. This project is an academic prototype, not a law-enforcement or medical system, and its alerts should support—not replace—independent verification.

## Setup

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Optional GPU acceleration requires a matching PyTorch installation for the local CUDA version. Keep all model paths and runtime options in `configs/`.

## Run

Run the import smoke test:

```powershell
pytest -q
```

Start the Streamlit shell:

```powershell
streamlit run app/streamlit_app.py
```

Generate a synthetic semantic dataset (consent-safe, no real personal data):

```powershell
python scripts/generate_scam_dialogues.py --rows 800 --scam-ratio 0.5
```

Train the semantic branch:

```powershell
python -c "from src.semantic.train import train; train('configs/semantic.yaml')"
```

Train the acoustic branch (after pointing dataset roots in `configs/acoustic.yaml`):

```powershell
python -c "from src.acoustic.train import train; train('configs/acoustic.yaml')"
```

Train FER2013 (after placing the consented/local CSV at the configured path):

```powershell
python -c "from src.visual.fer.train import train; train('configs/visual.yaml')"
```

Train the deepfake sequence model after placing FaceForensics++/Celeb-DF frame
sequences under the configured local root:

```powershell
python -c "from src.visual.deepfake.train import train; train('configs/visual.yaml')"
```

Train the fusion model on simulated multimodal call outputs and generate the
single-branch versus fused ablation report:

```powershell
python -c "from src.fusion.train import train; train('configs/fusion.yaml')"
python scripts/ablation_fusion.py
```

Launch the local Streamlit interface for recorded-call upload, webcam
snapshot preview, branch ablation switches, risk timeline, and explanations:

```powershell
streamlit run app/streamlit_app.py
```

Evaluation and profiling scripts write CSV and Markdown artifacts under
`reports/`:

```powershell
python scripts/evaluate.py --input reports/evaluation_input.csv
python scripts/profile_latency.py --callable package.module:function
python scripts/export_onnx.py --factory package.module:factory --example-shape 1 3 224 224
python scripts/bias_check.py --input reports/evaluation_input.csv --score-column fused
```

The evaluation CSV requires `y_true` plus score columns such as `acoustic`,
`semantic`, `visual`, and `fused`. Optional `skin_tone`, `gender`, and
`accent` columns enable subgroup analysis. ONNX export requires locally
installed ONNX/ONNX Runtime packages and never downloads models.

Use `configs/pipeline.yaml` to select an input source, enable or disable branches, choose CPU/GPU automatically, and configure the optional local JSONL log.

## Project layout

- `src/acoustic`, `src/semantic`, and `src/visual`: modality-specific preprocessing, training, and inference boundaries.
- `src/fusion`: late/attention fusion, temporal smoothing, and two-modality agreement rules.
- `src/pipeline`: chunk buffers and orchestration.
- `src/alerts`: explanations, warning overlay, and local logging.
- `src/utils`: YAML configuration, logging, reproducibility, and metrics.
- `data/`: local consented or synthetic data only; raw data is ignored by Git.

## Offline inference

Do not download models from inference code. Provision checkpoints and OCR/ASR assets during setup, set their local paths in YAML (`semantic.local_model_path` for semantic model and ASR model paths in runtime config), and run with network access disabled if possible. The warning text intentionally directs users to verify through official channels and call 1930.
