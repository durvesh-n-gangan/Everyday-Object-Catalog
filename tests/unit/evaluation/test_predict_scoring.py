"""Tests for turning predicted indices into metrics (no torch needed)."""

from __future__ import annotations

import pytest

from object_search.data.label_space import IGNORE_INDEX, LabelSpace
from object_search.evaluation.predict import score, selection_score

SPACE = LabelSpace(
    ("tableware_cup", "tableware_mug", "tools_drill"),
    {"color": ("blue", "red"), "size": ("large", "small")},
)


def test_class_scores_select_on_macro_f1_over_seen_classes() -> None:
    metrics = score("classification", SPACE, {"class": [0, 1, 1, 1]}, {"class": [0, 0, 1, 1]})

    assert metrics["accuracy"] == 0.75
    assert metrics["macro_f1_all_classes"] < metrics["macro_f1_seen_classes"]
    assert selection_score("classification", metrics) == metrics["macro_f1_seen_classes"]


def test_attribute_scores_skip_unlabeled_photos_and_empty_groups() -> None:
    metrics = score(
        "attributes",
        SPACE,
        {"color": [0, 1, 1], "size": [0, 0, 0]},
        {"color": [0, 1, IGNORE_INDEX], "size": [IGNORE_INDEX] * 3},
    )

    assert metrics["color"] == {"n": 2, "accuracy": 1.0, "macro_f1": 1.0}
    assert metrics["size"]["n"] == 0
    assert selection_score("attributes", metrics) == 1.0


def test_selection_fails_loudly_without_any_labeled_photo() -> None:
    unlabeled = {"color": [IGNORE_INDEX], "size": [IGNORE_INDEX]}
    metrics = score("attributes", SPACE, {"color": [0], "size": [0]}, unlabeled)

    with pytest.raises(ValueError, match="no attribute group"):
        selection_score("attributes", metrics)
