"""Smoke tests for the scaffold's importable modules."""

import importlib


MODULES = [
    "src.utils.config", "src.utils.logging", "src.utils.seed", "src.utils.metrics",
    "src.utils.interfaces", "src.acoustic.features", "src.acoustic.model",
    "src.acoustic.dataset", "src.acoustic.train", "src.acoustic.infer",
    "src.semantic.asr", "src.semantic.dataset", "src.semantic.model",
    "src.semantic.train", "src.semantic.infer", "src.visual.face_detect",
    "src.visual.model", "src.visual.infer",
    "src.visual.deepfake.model", "src.visual.deepfake.train", "src.visual.deepfake.infer",
    "src.visual.background.heuristics", "src.visual.background.model", "src.visual.background.infer",
    "src.visual.background.train",
    "src.visual.document_ocr.heuristics", "src.visual.document_ocr.model", "src.visual.document_ocr.infer",
    "src.visual.fer.model", "src.visual.fer.train", "src.visual.fer.infer",
    "src.fusion.fusion_model", "src.fusion.rules", "src.fusion.risk", "src.fusion.train",
    "src.pipeline.buffers", "src.pipeline.scheduler", "src.pipeline.realtime",
    "src.alerts.overlay", "src.alerts.explanations", "src.alerts.logger",
]


def test_all_scaffold_modules_import() -> None:
    """Ensure every declared module can be imported in a minimal environment."""
    for module_name in MODULES:
        assert importlib.import_module(module_name) is not None
