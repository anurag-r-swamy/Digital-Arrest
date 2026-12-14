"""Session-grouped dataset splitters to prevent data leakage across splits."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple


def split_dataset_grouped(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits samples into train/val/test by session_id to guarantee zero data leakage between splits.

    Clips or segments from the same session/recording are always kept in the same split.
    """
    if not samples:
        return [], [], []

    # Group by session_id or sample id
    sessions: Dict[str, List[Dict[str, Any]]] = {}
    session_labels: Dict[str, str] = {}

    for s in samples:
        sess_id = s.get("session_id") or s.get("id", "default")
        sessions.setdefault(sess_id, []).append(s)
        # Store dominant label for stratification
        session_labels[sess_id] = s.get("label", "Low")

    # Group sessions by label for stratified allocation
    label_sessions: Dict[str, List[str]] = {}
    for sess_id, lbl in session_labels.items():
        label_sessions.setdefault(lbl, []).append(sess_id)

    rng = random.Random(seed)

    train_sessions: List[str] = []
    val_sessions: List[str] = []
    test_sessions: List[str] = []

    total_ratio = train_ratio + val_ratio + test_ratio
    train_norm = train_ratio / total_ratio
    val_norm = val_ratio / total_ratio

    for lbl, sess_list in label_sessions.items():
        shuffled = list(sess_list)
        rng.shuffle(shuffled)
        n = len(shuffled)

        if n == 1:
            train_sessions.append(shuffled[0])
        elif n == 2:
            train_sessions.append(shuffled[0])
            test_sessions.append(shuffled[1])
        else:
            n_tr = max(1, int(round(n * train_norm)))
            n_v = max(1, int(round(n * val_norm)))
            if n_tr + n_v >= n:
                n_tr = max(1, n - 2)
                n_v = 1

            train_sessions.extend(shuffled[:n_tr])
            val_sessions.extend(shuffled[n_tr:n_tr + n_v])
            test_sessions.extend(shuffled[n_tr + n_v:])

    train_samples = [s for sess in train_sessions for s in sessions[sess]]
    val_samples = [s for sess in val_sessions for s in sessions[sess]]
    test_samples = [s for sess in test_sessions for s in sessions[sess]]

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)

    return train_samples, val_samples, test_samples
