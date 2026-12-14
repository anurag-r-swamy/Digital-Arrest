"""Reproducible train/validation/test split utilities for dataset manifests."""

from __future__ import annotations

import random
from typing import List, Tuple

from vidarrestnet.dataset.manifest import DatasetSample


def split_dataset(
    samples: List[DatasetSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[DatasetSample], List[DatasetSample], List[DatasetSample]]:
    """Splits samples into train, validation, and test partitions with reproducible random seed."""
    if not samples:
        return [], [], []

    total_ratio = train_ratio + val_ratio + test_ratio
    train_norm = train_ratio / total_ratio
    val_norm = val_ratio / total_ratio

    # Stratified shuffle by label
    label_groups = {}
    for s in samples:
        label_groups.setdefault(s.label, []).append(s)

    rng = random.Random(seed)
    train_set: List[DatasetSample] = []
    val_set: List[DatasetSample] = []
    test_set: List[DatasetSample] = []

    for label, group in label_groups.items():
        shuffled = list(group)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(round(n * train_norm))) if n > 2 else 1
        n_val = max(0, int(round(n * val_norm))) if n - n_train > 1 else 0

        train_part = shuffled[:n_train]
        val_part = shuffled[n_train:n_train + n_val]
        test_part = shuffled[n_train + n_val:]

        train_set.extend(train_part)
        val_set.extend(val_part)
        test_set.extend(test_part)

    # Final shuffle
    rng.shuffle(train_set)
    rng.shuffle(val_set)
    rng.shuffle(test_set)

    return train_set, val_set, test_set
