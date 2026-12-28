"""Example task plugin computing Top-1 classification accuracy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def evaluate(
    outputs: dict[str, np.ndarray],
    labels_path: str | None,
) -> dict[str, float]:
    """Compute Top-1 accuracy from the first output tensor against JSON class indices.

    Supported JSON label formats:
    - `[0, 2, 1, ...]`
    - `{"labels": [0, 2, 1, ...]}`
    """
    if not outputs:
        raise ValueError("No network outputs provided to classification plugin")
    if not labels_path:
        raise ValueError("example_classification plugin requires data.labels_path")

    raw_labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    if isinstance(raw_labels, dict):
        label_list = raw_labels["labels"]
    elif isinstance(raw_labels, list):
        label_list = raw_labels
    else:
        raise ValueError("Expected JSON list or {'labels': [...]} in labels_path")

    logits = next(iter(outputs.values()))
    targets = np.asarray(label_list, dtype=np.int64)
    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            f"Sample count mismatch: outputs={logits.shape[0]} vs labels={targets.shape[0]}"
        )

    predictions = np.argmax(logits, axis=-1)
    top1 = float(np.mean(predictions == targets))
    return {"top1_accuracy": round(top1, 6)}
