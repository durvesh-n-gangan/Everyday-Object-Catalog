"""Run a model over a set of photos and score its predictions with the S3 metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from object_search.data.label_space import IGNORE_INDEX, LabelSpace
from object_search.evaluation.metrics import attribute_metrics, classification_metrics

CLASS_OUTPUT = "class"


def predict(model: Any, loader: Any, device: str, amp: bool = False) -> tuple[dict[str, Any], Any]:
    """Logits per output (`class`, or one per attribute group) and the targets, on the CPU.

    Targets have one column per output, in the same order.
    """
    import torch

    model.eval()
    batches: dict[str, list[Any]] = {}
    targets = []
    with torch.inference_mode():
        for photos, batch_targets in loader:
            with torch.autocast(device_type=device, enabled=amp):
                outputs = model(photos.to(device))
            if not isinstance(outputs, dict):
                outputs = {CLASS_OUTPUT: outputs}
            for name, logits in outputs.items():
                batches.setdefault(name, []).append(logits.float().cpu())
            targets.append(batch_targets.reshape(len(batch_targets), -1))
    return {name: torch.cat(parts) for name, parts in batches.items()}, torch.cat(targets)


def score(
    task: str,
    space: LabelSpace,
    predictions: Mapping[str, Sequence[int]],
    targets: Mapping[str, Sequence[int]],
) -> dict[str, Any]:
    """Metrics for predicted and true indices, both keyed by output name."""
    if task == "classification":
        names = space.class_names
        return classification_metrics(
            [names[i] for i in targets[CLASS_OUTPUT]],
            [names[i] for i in predictions[CLASS_OUTPUT]],
            names,
        )
    return {
        group: attribute_metrics(
            [None if i == IGNORE_INDEX else values[i] for i in targets[group]],
            [values[i] for i in predictions[group]],
        )
        for group, values in space.attributes.items()
    }


def selection_score(task: str, metrics: Mapping[str, Any]) -> float:
    """The number that picks the best epoch, as in the notebook.

    Classes: macro-F1 over seen classes. Attributes: the mean of the groups' macro-F1, skipping a
    group with no labeled validation photo.
    """
    if task == "classification":
        return float(metrics["macro_f1_seen_classes"])
    scores = [m["macro_f1"] for m in metrics.values() if not math.isnan(m["macro_f1"])]
    if not scores:
        raise ValueError("no attribute group has a labeled validation photo")
    return sum(scores) / len(scores)


def as_indices(outputs: Mapping[str, Any], targets: Any) -> tuple[dict, dict]:
    """Turn `predict`'s tensors into the plain index lists that `score` takes."""
    predicted = {name: logits.argmax(1).tolist() for name, logits in outputs.items()}
    return predicted, {name: targets[:, i].tolist() for i, name in enumerate(outputs)}
