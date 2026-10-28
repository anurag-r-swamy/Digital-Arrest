"""Focused tests for concurrent branch execution and risk events."""

import numpy as np

from src.pipeline.realtime import RealtimePipeline, risk_event_to_dict
from src.utils.interfaces import BranchOutput


class FakeBranch:
    """Deterministic branch test double."""

    def __init__(self, score: float) -> None:
        self.score = score

    def infer(self, chunk: object) -> BranchOutput:
        del chunk
        return BranchOutput(self.score, np.ones(4, dtype=np.float32), {}, "test evidence")


class FakeFusion:
    """Mean-score fusion test double for dependency-light testing."""

    def combine(self, outputs: dict[str, BranchOutput]) -> BranchOutput:
        return BranchOutput(
            score=sum(output.score for output in outputs.values()) / len(outputs),
            embedding=np.concatenate([output.embedding for output in outputs.values()]),
            labels={},
            explanation="fused",
        )


def test_pipeline_emits_risk_event_and_json_safe_payload() -> None:
    """Two high branches should satisfy the High-risk agreement rule."""
    pipeline = RealtimePipeline(
        branches={"acoustic": FakeBranch(0.9), "semantic": FakeBranch(0.85)},
        fusion=FakeFusion(),
        high_threshold=0.75,
        minimum_modalities=2,
    )
    event = pipeline.process(object())
    payload = risk_event_to_dict(event)
    assert event.level == "High"
    assert event.rule_applied is True
    assert payload["branches"]["acoustic"]["score"] == 0.9
