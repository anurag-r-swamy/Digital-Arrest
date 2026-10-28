"""Focused tests for temporal FER interpretation."""

from src.visual.fer.model import TemporalEmotionAggregator


def test_temporal_aggregator_maps_fear_and_panic() -> None:
    """Repeated fear/surprise should produce elevated fear and panic."""
    aggregator = TemporalEmotionAggregator(window_seconds=10.0)
    first = aggregator.update(
        0.0,
        {"angry": 0.0, "disgust": 0.0, "fear": 0.8, "happy": 0.0, "sad": 0.0, "surprise": 0.2, "neutral": 0.0},
    )
    second = aggregator.update(
        2.0,
        {"angry": 0.0, "disgust": 0.0, "fear": 0.7, "happy": 0.0, "sad": 0.0, "surprise": 0.3, "neutral": 0.0},
    )
    assert first.scores["fear"] > 0.8
    assert second.scores["panic"] > 0.4
    assert second.dominant_emotion == "fear"
