"""Tests for ranking photos by probabilities or CLIP vectors (numpy only)."""

from __future__ import annotations

import numpy as np
import pytest

from object_search.retrieval.scorer import (
    ProbabilityTable,
    cosine_scores,
    structured_scores,
    top_k,
)


def pool() -> ProbabilityTable:
    return ProbabilityTable(
        class_names=("electronics_mouse", "electronics_keyboard"),
        class_probs=np.array([[0.95, 0.05], [0.95, 0.05], [0.05, 0.95]]),
        attribute_values={"color": ("black", "white"), "material": ("plastic", "metal")},
        attribute_probs={
            "color": np.array([[0.9, 0.1], [0.1, 0.9], [0.9, 0.1]]),
            "material": np.array([[0.85, 0.15], [0.85, 0.15], [0.9, 0.1]]),
        },
    )


def test_product_of_probabilities_acts_like_a_soft_and() -> None:
    scores = structured_scores(pool(), "electronics_mouse", color="black", material="plastic")

    # black plastic mouse, white plastic mouse, black plastic keyboard
    assert scores == pytest.approx([0.95 * 0.9 * 0.85, 0.95 * 0.1 * 0.85, 0.05 * 0.9 * 0.9])
    assert list(top_k(scores, 2)) == [0, 1]


def test_fields_left_out_do_not_filter() -> None:
    scores = structured_scores(pool(), "electronics_keyboard")

    assert scores == pytest.approx([0.05, 0.05, 0.95])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"class_label": "toaster"}, "unknown class_label"),
        ({"class_label": "electronics_mouse", "color": "plaid"}, "unknown color"),
        ({"class_label": "electronics_mouse", "material": "wood"}, "unknown material"),
    ],
)
def test_unknown_fields_are_rejected(kwargs: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        structured_scores(pool(), **kwargs)


def test_table_shapes_are_checked() -> None:
    with pytest.raises(ValueError, match="class names"):
        ProbabilityTable(("a",), np.ones((2, 2)), {}, {})
    with pytest.raises(ValueError, match="color probabilities"):
        ProbabilityTable(("a",), np.ones((2, 1)), {"color": ("x",)}, {"color": np.ones((3, 1))})


def test_cosine_scores_and_ties_keep_pool_order() -> None:
    unit = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])

    scores = cosine_scores(np.array([1.0, 0.0]), unit)

    assert list(scores) == [1.0, 0.0, 1.0]
    assert list(top_k(scores, 3)) == [0, 2, 1]
    with pytest.raises(ValueError):
        cosine_scores(np.array([1.0, 0.0, 0.0]), unit)
    with pytest.raises(ValueError):
        top_k(scores, 0)
