"""Losses for the two tasks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from object_search.data.label_space import IGNORE_INDEX
from object_search.evaluation.predict import CLASS_OUTPUT


def task_loss(
    task: str,
    outputs: Any,
    targets: Any,
    label_smoothing: float = 0.0,
    weights: Mapping[str, Any] | None = None,
) -> Any:
    """`outputs` is a logits tensor for classes, or one per group for attributes.

    `weights` holds one weight per label for each output (`class`, or the attribute group).
    """
    from torch.nn import functional as F

    if task == "classification":
        weight = None if weights is None else weights[CLASS_OUTPUT]
        return F.cross_entropy(
            outputs, targets.reshape(-1), weight=weight, label_smoothing=label_smoothing
        )
    return attribute_loss(outputs, targets, label_smoothing, weights)


def shift_logits(outputs: Any, offsets: Mapping[str, Any]) -> Any:
    """`outputs` with each label's offset added, in the shape `task_loss` expects."""
    if isinstance(outputs, dict):
        return {group: logits + offsets[group] for group, logits in outputs.items()}
    return outputs + offsets[CLASS_OUTPUT]


def attribute_loss(
    outputs: dict[str, Any],
    targets: Any,
    label_smoothing: float = 0.0,
    weights: Mapping[str, Any] | None = None,
) -> Any:
    """Sum of each group's cross-entropy over the photos labeled for that group.

    A group with no labeled photo in the batch adds nothing. The zero term keeps the result
    connected to the model, so `backward()` works even when the whole batch is unlabeled.
    """
    from torch.nn import functional as F

    loss = sum(logits.sum() for logits in outputs.values()) * 0.0
    for column, (group, logits) in enumerate(outputs.items()):
        labels = targets[:, column]
        labeled = labels != IGNORE_INDEX
        if labeled.any():
            loss = loss + F.cross_entropy(
                logits[labeled],
                labels[labeled],
                weight=None if weights is None else weights[group],
                label_smoothing=label_smoothing,
            )
    return loss
