"""Tests for object-level results, calibration, statistics, latency and JSON reports."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import softmax

from object_search.evaluation.calibration import (
    calibrate,
    expected_calibration_error,
    fit_temperature,
)
from object_search.evaluation.latency import measure_latency
from object_search.evaluation.objects import object_level
from object_search.evaluation.report import write_metrics
from object_search.evaluation.stats import mcnemar, seed_summary


def test_object_level_counts_all_none_and_mixed() -> None:
    result = object_level(["a", "a", "b", "b", "c"], [True, True, False, False, True])

    assert result == {
        "objects": 3,
        "every_photo_right": 2,
        "no_photo_right": 1,
        "some_photos_right": 0,
        "share_seen_in_at_least_one_photo": pytest.approx(2 / 3),
    }
    with pytest.raises(ValueError):
        object_level(["a"], [])


def test_ece_on_known_bins() -> None:
    probabilities = np.array([[0.9, 0.1], [0.9, 0.1]])  # 90% confident, half right

    assert expected_calibration_error(probabilities, np.array([0, 1])) == pytest.approx(0.4)


def test_fit_temperature_recovers_how_overconfident_logits_were() -> None:
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(4000, 5)) * 2
    targets = np.array([rng.choice(5, p=p) for p in softmax(true_logits, axis=1)])

    assert fit_temperature(true_logits * 3, targets) == pytest.approx(3.0, rel=0.1)
    report = calibrate(true_logits * 3, targets)
    assert report["ece_after"] < report["ece_before"]


def test_mcnemar_exact_two_sided_p_value() -> None:
    a = [True] * 10 + [False] * 2 + [True] * 5
    b = [False] * 10 + [True] * 2 + [True] * 5

    result = mcnemar(a, b)

    assert (result["only_a_right"], result["only_b_right"]) == (10, 2)
    assert result["p_value"] == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert mcnemar([True], [True])["p_value"] == 1.0
    with pytest.raises(ValueError):
        mcnemar([True], [])


def test_seed_summary_matches_the_saved_seed_study() -> None:
    summary = seed_summary([0.7578, 0.7467, 0.7583])  # MobileViT-S, seeds 42-44

    assert round(summary["mean"], 3) == 0.754
    assert round(summary["std"], 3) == 0.007
    with pytest.raises(ValueError):
        seed_summary([0.7])


def test_latency_uses_the_given_clock() -> None:
    ticks = itertools.count(step=0.002)
    calls = []

    result = measure_latency(
        lambda: calls.append(1), warmup=2, repeats=3, clock=lambda: next(ticks)
    )

    assert len(calls) == 5
    assert result == {"repeats": 3, "mean_ms": pytest.approx(2.0), "std_ms": pytest.approx(0.0)}
    with pytest.raises(ValueError):
        measure_latency(lambda: None, repeats=1)


def test_reports_record_the_dataset_version_and_become_plain_json(tmp_path: Path) -> None:
    path = tmp_path / "out" / "metrics.json"

    write_metrics(path, {"acc": np.float64(0.5), "f1": math.nan, "ns": (1, 2)}, "v1", "test")

    document = json.loads(path.read_text())
    assert document == {
        "dataset_version": "v1",
        "source": "test",
        "metrics": {"acc": 0.5, "f1": None, "ns": [1, 2]},
    }
    with pytest.raises(ValueError, match="dataset version"):
        write_metrics(path, {}, "", "test")
