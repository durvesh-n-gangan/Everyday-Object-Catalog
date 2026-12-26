"""Tests for the search benchmark's queries and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from object_search.retrieval.benchmark import (
    build_queries,
    ranking_metrics,
    relevant_photos,
    run_benchmark,
)


def attributes(color: str, material: str = "plastic") -> str:
    return f"color:{color};material:{material};condition:new;size:small"


LABELS = ["tableware_cup"] * 9 + ["stationery_pen"] * 3
ATTRIBUTES = [attributes(c) for c in ["red"] * 4 + ["blue"] * 3 + ["unknown"] * 2 + ["red"] * 3]


def test_queries_are_the_common_known_combinations() -> None:
    queries = build_queries(LABELS, ATTRIBUTES)

    assert [q.text for q in queries] == [
        "a photo of a red plastic cup",
        "a photo of a red plastic pen",  # equally common ones in alphabetical order
        "a photo of a blue plastic cup",
    ]
    assert len(build_queries(LABELS, ATTRIBUTES, per_class=1)) == 2
    assert len(build_queries(LABELS, ATTRIBUTES, max_queries=1)) == 1
    assert len(build_queries(LABELS, ATTRIBUTES, min_relevant=4)) == 1


def test_a_relevant_photo_matches_class_color_and_material() -> None:
    query = build_queries(LABELS, ATTRIBUTES)[0]

    assert relevant_photos(query, LABELS, ATTRIBUTES).tolist() == [True] * 4 + [False] * 8


def test_ranking_metrics_on_a_known_order() -> None:
    relevant = np.array([True, False, True] + [False] * 9)
    scores = -np.arange(12.0)

    found = ranking_metrics(scores, relevant)

    assert found["precision_at_5"] == pytest.approx(2 / 5)
    assert found["recall_at_10"] == 1.0
    assert found["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    with pytest.raises(ValueError, match="at least one relevant"):
        ranking_metrics(scores, np.zeros(12, dtype=bool))
    with pytest.raises(ValueError, match="scores for"):
        ranking_metrics(scores[:3], relevant)


def test_a_perfect_search_scores_better_than_a_reversed_one() -> None:
    queries = build_queries(LABELS, ATTRIBUTES)
    perfect = lambda q: relevant_photos(q, LABELS, ATTRIBUTES).astype(float)  # noqa: E731

    results = run_benchmark(
        queries, LABELS, ATTRIBUTES, {"good": perfect, "bad": lambda q: -perfect(q)}
    )

    assert results["good"]["average_precision"] == results["good"]["recall_at_10"] == 1.0
    assert results["bad"]["average_precision"] < 0.5
    with pytest.raises(ValueError, match="too few"):
        run_benchmark([], LABELS, ATTRIBUTES, {})
