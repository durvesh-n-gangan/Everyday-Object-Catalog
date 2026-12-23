"""Losses for the two tasks."""

from __future__ import annotations

from typing import Any

from object_search.data.label_space import IGNORE_INDEX


def task_loss(task: str, outputs: Any, targets: Any, label_smoothing: float = 0.0) -> Any:
    """`outputs` is a logits tensor for classes, or one per group for attributes."""
    from torch.nn import functional as F

    if task == "classification":
        return F.cross_entropy(outputs, targets.reshape(-1), label_smoothing=label_smoothing)
    return attribute_loss(outputs, targets)


def attribute_loss(outputs: dict[str, Any], targets: Any) -> Any:
    """Sum of each group's cross-entropy over the photos labeled for that group.

    A group with no labeled photo in the batch adds nothing. The zero term keeps the result
    connected to the model, so `backward()` works even when the whole batch is unlabeled.
    """
    from torch.nn import functional as F

    loss = sum(logits.sum() for logits in outputs.values()) * 0.0
    for column, logits in enumerate(outputs.values()):
        labels = targets[:, column]
        labeled = labels != IGNORE_INDEX
        if labeled.any():
            loss = loss + F.cross_entropy(logits[labeled], labels[labeled])
    return loss
