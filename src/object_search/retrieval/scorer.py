"""Rank pool photos for a query, without any deep-learning library.

Structured search multiplies the fine-tuned models' probabilities, P(class) x P(color) x
P(material), so a photo ranks high only if it matches every requested field. Free-text search
compares unit-length CLIP vectors, where cosine similarity is a dot product.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProbabilityTable:
    """Model probabilities for every photo in a search pool (one row per photo)."""

    class_names: tuple[str, ...]
    class_probs: np.ndarray  # (photos, classes)
    attribute_values: Mapping[str, tuple[str, ...]]
    attribute_probs: Mapping[str, np.ndarray]  # group -> (photos, values)

    def __post_init__(self) -> None:
        photos, classes = self.class_probs.shape
        if classes != len(self.class_names):
            raise ValueError(f"{classes} class columns but {len(self.class_names)} class names")
        for group, probs in self.attribute_probs.items():
            if probs.shape != (photos, len(self.attribute_values[group])):
                raise ValueError(f"{group} probabilities have shape {probs.shape}")


def structured_scores(
    table: ProbabilityTable,
    class_label: str,
    color: str | None = None,
    material: str | None = None,
) -> np.ndarray:
    if class_label not in table.class_names:
        raise ValueError(f"unknown class_label {class_label!r}")
    scores = table.class_probs[:, table.class_names.index(class_label)].astype(float)
    for group, value in (("color", color), ("material", material)):
        if value is None:
            continue
        values = table.attribute_values.get(group, ())
        if value not in values:
            raise ValueError(f"unknown {group} {value!r}")
        scores = scores * table.attribute_probs[group][:, values.index(value)]
    return scores


def cosine_scores(query: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Similarity of one unit query vector to each unit row of `pool`."""
    if query.ndim != 1 or pool.ndim != 2 or pool.shape[1] != query.shape[0]:
        raise ValueError(f"query {query.shape} does not match pool {pool.shape}")
    return pool @ query


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k best scores, best first; ties keep pool order."""
    if k < 1:
        raise ValueError("k must be at least 1")
    return np.argsort(-scores, kind="stable")[:k]
