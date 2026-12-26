"""Score photo search: queries made from the labels, and precision, recall and average precision.

A photo is relevant when its class, color and material all match the query. The query builder is
the notebook's, so the old results can be reproduced.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from object_search.data.captions import object_name
from object_search.data.label_space import UNKNOWN, parse_attributes

MAX_QUERIES = 50
MIN_RELEVANT = 3
PER_CLASS = 2
PRECISION_K = 5
RECALL_K = 10


@dataclass(frozen=True)
class BenchmarkQuery:
    text: str
    class_label: str
    color: str
    material: str


def build_queries(
    class_labels: Sequence[str],
    attributes: Sequence[str],
    max_queries: int = MAX_QUERIES,
    min_relevant: int = MIN_RELEVANT,
    per_class: int = PER_CLASS,
) -> list[BenchmarkQuery]:
    """The most common class, color and material combinations, at most `per_class` per class."""
    pool = _pool_table(class_labels, attributes)
    known = pool[(pool["color"] != UNKNOWN) & (pool["material"] != UNKNOWN)]
    keys = ["class_label", "color", "material"]
    counts = known.groupby(keys).size().rename("photos").reset_index()
    counts = counts[counts["photos"] >= min_relevant]
    counts = counts.sort_values(["photos", *keys], ascending=[False, True, True, True])
    counts = counts[counts.groupby("class_label").cumcount() < per_class].head(max_queries)
    return [
        BenchmarkQuery(
            f"a photo of a {color} {material} {object_name(label)}", label, color, material
        )
        for label, color, material in counts[keys].itertuples(index=False)
    ]


def relevant_photos(
    query: BenchmarkQuery, class_labels: Sequence[str], attributes: Sequence[str]
) -> np.ndarray:
    pool = _pool_table(class_labels, attributes)
    return (
        (pool["class_label"] == query.class_label)
        & (pool["color"] == query.color)
        & (pool["material"] == query.material)
    ).to_numpy()


def ranking_metrics(scores: np.ndarray, relevant: np.ndarray) -> dict[str, float]:
    """Precision at 5, recall at 10 and average precision of one ranked pool."""
    if scores.shape != relevant.shape:
        raise ValueError(f"{len(scores)} scores for {len(relevant)} photos")
    if not relevant.any():
        raise ValueError("a query needs at least one relevant photo")
    hits = relevant[np.argsort(-scores, kind="stable")]
    precision = hits.cumsum() / np.arange(1, len(hits) + 1)
    return {
        "precision_at_5": float(hits[:PRECISION_K].mean()),
        "recall_at_10": float(hits[:RECALL_K].sum() / hits.sum()),
        "average_precision": float(precision[hits].mean()),
    }


def run_benchmark(
    queries: Sequence[BenchmarkQuery],
    class_labels: Sequence[str],
    attributes: Sequence[str],
    methods: Mapping[str, Callable[[BenchmarkQuery], np.ndarray]],
) -> dict[str, dict[str, float]]:
    """The mean metrics of each method, which scores every pool photo for a query."""
    if not queries:
        raise ValueError("the pool has too few labeled photos for a benchmark query")
    relevant = [relevant_photos(query, class_labels, attributes) for query in queries]
    results = {}
    for name, score in methods.items():
        rows = [ranking_metrics(score(q), hits) for q, hits in zip(queries, relevant, strict=True)]
        results[name] = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
    return results


def _pool_table(class_labels: Sequence[str], attributes: Sequence[str]) -> pd.DataFrame:
    found = [parse_attributes(text) for text in attributes]
    return pd.DataFrame(
        {
            "class_label": list(class_labels),
            "color": [values.get("color", UNKNOWN) for values in found],
            "material": [values.get("material", UNKNOWN) for values in found],
        }
    )
