"""Classification and attribute metrics.

Macro-F1 has two conventions in this project, and both are reported:
- `macro_f1_all_classes` averages over every class; a class with no validation photo scores 0
  (the notebook's sklearn evaluation, e.g. 0.751 for MobileViT-S on D2).
- `macro_f1_seen_classes` skips classes that appear in neither targets nor predictions
  (the training loop's torchmetrics value, e.g. 0.758 for the same model).
With exactly one such class out of n, seen x (n - 1) / n == all.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score

DOMAIN_PREFIXES = (
    "small_appliances", "home_storage", "food_storage", "personal_care", "electronics",
    "stationery", "tableware", "clothing", "footwear", "travel", "kitchen", "sports",
    "medical", "cosmetics", "arts", "tools", "bathroom", "furniture", "cleaning",
)  # fmt: skip
MISSING_LABELS = frozenset({"", "unknown"})


def domain_of(class_name: str) -> str:
    """`tableware_mug` -> `tableware`; used to score "right domain, wrong class"."""
    for prefix in DOMAIN_PREFIXES:
        if class_name.startswith(prefix + "_"):
            return prefix
    return class_name.split("_")[0]


def classification_metrics(
    targets: Sequence[str], predictions: Sequence[str], class_names: Sequence[str]
) -> dict[str, float | int]:
    _check_pairs(targets, predictions)
    unknown = (set(targets) | set(predictions)) - set(class_names)
    if unknown:
        raise ValueError(f"labels not in the class list: {sorted(unknown)[:5]}")
    t = np.asarray(targets, dtype=object)
    p = np.asarray(predictions, dtype=object)
    seen = sorted(set(targets) | set(predictions))
    return {
        "n": len(t),
        "classes": len(class_names),
        "accuracy": float((t == p).mean()),
        "macro_f1_all_classes": _f1(t, p, list(class_names), "macro"),
        "macro_f1_seen_classes": _f1(t, p, seen, "macro"),
        "weighted_f1": _f1(t, p, list(class_names), "weighted"),
        "domain_accuracy": float(
            np.mean([domain_of(a) == domain_of(b) for a, b in zip(t, p, strict=True)])
        ),
    }


def attribute_metrics(
    targets: Sequence[str | None], predictions: Sequence[str]
) -> dict[str, float | int]:
    """Accuracy and macro-F1 for one attribute group, ignoring photos whose label is unknown."""
    _check_pairs(targets, predictions)
    keep = [
        (t, p)
        for t, p in zip(targets, predictions, strict=True)
        if t is not None and t not in MISSING_LABELS
    ]
    if not keep:
        return {"n": 0, "accuracy": float("nan"), "macro_f1": float("nan")}
    t = np.asarray([pair[0] for pair in keep], dtype=object)
    p = np.asarray([pair[1] for pair in keep], dtype=object)
    labels = sorted(set(t) | set(p))
    return {
        "n": len(t),
        "accuracy": float((t == p).mean()),
        "macro_f1": _f1(t, p, labels, "macro"),
    }


def _f1(targets: np.ndarray, predictions: np.ndarray, labels: list[str], average: str) -> float:
    return float(f1_score(targets, predictions, labels=labels, average=average, zero_division=0))


def _check_pairs(targets: Sequence[object], predictions: Sequence[object]) -> None:
    if len(targets) != len(predictions):
        raise ValueError(f"{len(targets)} targets but {len(predictions)} predictions")
    if not targets:
        raise ValueError("no predictions to score")
