"""Tests for classification and attribute metrics."""

from __future__ import annotations

import math
import random

import pytest

from object_search.evaluation.metrics import attribute_metrics, classification_metrics, domain_of

CLASSES = ["tableware_mug", "tableware_cup", "stationery_pen", "footwear_sneakers"]


def test_hand_computed_classification_metrics() -> None:
    targets = ["tableware_mug", "tableware_mug", "tableware_cup", "stationery_pen"]
    guesses = ["tableware_mug", "tableware_cup", "tableware_cup", "stationery_pen"]

    m = classification_metrics(targets, guesses, CLASSES)

    assert m["accuracy"] == 0.75
    assert m["domain_accuracy"] == 1.0  # the miss stays inside tableware
    # F1: mug 2/3, cup 2/3, pen 1, sneakers 0 (no photo, never predicted)
    assert m["macro_f1_all_classes"] == pytest.approx((2 / 3 + 2 / 3 + 1 + 0) / 4)
    assert m["macro_f1_seen_classes"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert m["weighted_f1"] == pytest.approx((2 * 2 / 3 + 1 * 2 / 3 + 1 * 1) / 4)


@pytest.mark.parametrize("seed", range(5))
def test_the_two_macro_f1_conventions_differ_by_n_minus_one_over_n(seed: int) -> None:
    rng = random.Random(seed)
    classes = [f"tableware_c{i}" for i in range(10)]
    present = classes[:-1]  # the last class has no photo and is never predicted
    targets = [rng.choice(present) for _ in range(200)]
    guesses = [t if rng.random() < 0.7 else rng.choice(present) for t in targets]

    m = classification_metrics(targets, guesses, classes)

    assert m["macro_f1_seen_classes"] * 9 / 10 == pytest.approx(m["macro_f1_all_classes"])


def test_rejects_labels_outside_the_class_list_and_bad_lengths() -> None:
    with pytest.raises(ValueError, match="not in the class list"):
        classification_metrics(["mystery"], ["mystery"], CLASSES)
    with pytest.raises(ValueError, match="2 targets but 1"):
        classification_metrics(["tableware_mug"] * 2, ["tableware_mug"], CLASSES)
    with pytest.raises(ValueError, match="no predictions"):
        classification_metrics([], [], CLASSES)


def test_domain_of_uses_known_prefixes() -> None:
    assert domain_of("small_appliances_electric_kettle") == "small_appliances"
    assert domain_of("odd_thing") == "odd"


def test_attribute_metrics_skip_unknown_labels() -> None:
    m = attribute_metrics(["red", "unknown", None, "blue", ""], ["red", "red", "red", "red", "x"])

    assert m["n"] == 2
    assert m["accuracy"] == 0.5
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0) / 2)


def test_attribute_metrics_with_nothing_known() -> None:
    m = attribute_metrics(["unknown"], ["red"])

    assert m["n"] == 0
    assert math.isnan(m["accuracy"])
