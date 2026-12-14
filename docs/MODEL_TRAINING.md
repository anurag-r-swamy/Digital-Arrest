# VidArrestNet Model Training and Checkpointing Guide

## 1. Multimodal Deep Learning Classifier

The multimodal fusion architecture (`MultimodalFusionNet`) combines 4 embedding branches:
- **Visual Branch**: 256 dimensions
- **Acoustic Branch**: 128 dimensions
- **Semantic Branch**: 64 dimensions
- **Metadata Branch**: 32 dimensions
- **Total Concatenated Input**: 480 dimensions

Classifier:
```
Linear(480 -> 256) -> ReLU -> Dropout(0.4) ->
Linear(256 -> 128) -> ReLU -> Dropout(0.3) ->
Linear(128 -> 4) -> CrossEntropyLoss
```

## 2. Training with User-Supplied Data

1. Place your labeled manifest at `data/datasets/labels/train_manifest.json`.
2. Run the training script:
   ```powershell
   python scripts/train_fusion.py --manifest data/datasets/labels/train_manifest.json --epochs 10 --batch-size 8
   ```
3. Checkpoints are automatically saved to `data/models/checkpoints/fusion_checkpoint.pt` using `CheckpointManager`.

## 3. Evaluation and Benchmarking

Run the evaluation script to compute accuracy, macro F1, precision, recall, false positive rate, false negative rate, and latency benchmarks:

```powershell
python scripts/evaluate_model.py --manifest data/datasets/labels/test_manifest.json --checkpoint data/models/checkpoints/fusion_checkpoint.pt
```

If no manifest is passed, `evaluate_model.py` runs against the 8 standardized synthetic baseline scenarios.

## 4. Integrity and Corruption Handling

- `CheckpointManager` verifies that loaded `.pt` files contain valid model dictionaries and compatible layer shapes.
- If a checkpoint is corrupted or mismatched, the application catches the error, logs a warning, and retains the verified explainable baseline detector without crashing.
