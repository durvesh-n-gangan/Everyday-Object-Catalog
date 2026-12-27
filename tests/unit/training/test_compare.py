"""Tests for choosing a recipe and a model from finished runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from object_search.cli import main
from object_search.training.compare import (
    best_recipe,
    compare_recipes,
    finished_runs,
    search_pair,
)


def manifest(model: str, recipe: str, seed: int, score: float, **changes: Any) -> dict[str, Any]:
    run = {
        "run_name": f"{model}_{changes.get('task', 'classification')}_{recipe}_{seed}",
        "task": "classification",
        "dataset": "D2",
        "dataset_version": "v2",
        "seed": seed,
        "best_val_macro_f1": score,
        "recipe": {"recipe": recipe, "model_name": model},
    }
    return {**run, **changes}


def study(modern: dict[str, list[float]]) -> list[dict[str, Any]]:
    baseline = {"a": [0.80, 0.81, 0.82], "b": [0.70, 0.71, 0.72]}
    return [
        manifest(model, recipe, 42 + i, score)
        for recipe, scores in (("baseline", baseline), ("modern", modern))
        for model, values in scores.items()
        for i, score in enumerate(values)
    ]


@pytest.mark.parametrize(
    ("modern", "chosen"),
    [
        ({"a": [0.84, 0.85, 0.86], "b": [0.75, 0.76, 0.77]}, "modern"),
        ({"a": [0.79, 0.80, 0.81], "b": [0.85, 0.86, 0.87]}, "baseline"),  # one model got worse
        ({"a": [0.805, 0.815, 0.825], "b": [0.70, 0.72, 0.73]}, "baseline"),  # within the noise
        ({"a": [0.90, 0.91, 0.92]}, "baseline"),  # the other model was not trained
        ({"a": [0.90], "b": [0.90]}, "baseline"),  # one seed cannot show the noise
        ({}, "baseline"),
    ],
)
def test_the_new_recipe_must_help_every_model_by_more_than_the_noise(
    modern: dict[str, list[float]], chosen: str
) -> None:
    assert compare_recipes(study(modern), "modern")["chosen"] == chosen


@pytest.mark.parametrize(
    ("task", "dataset", "scores", "chosen"),
    [
        ("attributes", "D2", {"a": 0.55, "b": 0.60}, "modern"),
        ("attributes", "D2", {"a": 0.55, "b": 0.52}, "baseline"),  # colors suffered
        ("classification", "D1", {"a": 0.62, "b": 0.59}, "modern"),  # one small drop is chance
        ("classification", "D1", {"a": 0.50, "b": 0.60}, "baseline"),
    ],
)
def test_the_new_recipe_must_not_harm_attributes_or_team_16(
    task: str, dataset: str, scores: dict[str, float], chosen: str
) -> None:
    runs = study({"a": [0.84, 0.85, 0.86], "b": [0.75, 0.76, 0.77]})
    for model, score in scores.items():
        for recipe, value in (("baseline", 0.60 if dataset == "D1" else 0.57), ("modern", score)):
            runs.append(manifest(model, recipe, 42, value, task=task, dataset=dataset))

    result = compare_recipes(runs, "modern")

    assert result["chosen"] == chosen
    assert ("but worse on" in result["reason"]) == (chosen == "baseline")


def test_a_candidate_gets_no_credit_for_what_its_parent_gained() -> None:
    runs = study({"a": [0.84, 0.85, 0.86], "b": [0.75, 0.76, 0.77]})
    for model, scores in {"a": [0.84, 0.84, 0.86], "b": [0.75, 0.76, 0.77]}.items():
        runs += [manifest(model, "weighted", 42 + i, score) for i, score in enumerate(scores)]

    assert compare_recipes(runs, "weighted")["chosen"] == "weighted"  # the wrong question
    assert compare_recipes(runs, "weighted", "modern")["chosen"] == "modern"


def task_study(scores: dict[str, float], team16: float = 0.4) -> list[dict[str, Any]]:
    runs = []
    for recipe, score in scores.items():
        for model in "ab":
            for i in range(3):
                value = score + i / 100
                runs.append(manifest(model, recipe, 42 + i, value, task="attributes"))
            d1 = 0.4 if recipe == "modern" else team16
            runs.append(manifest(model, recipe, 42, d1, task="attributes", dataset="D1"))
    return runs


def test_each_task_can_choose_the_candidate_that_gains_most() -> None:
    # The class runs got much worse, which does not matter for the attributes.
    classes = study({"a": [0.1, 0.1, 0.1], "b": [0.1, 0.1, 0.1]})
    runs = classes + task_study({"modern": 0.50, "weighted": 0.53, "smooth": 0.55})

    result = best_recipe(runs, ["weighted", "smooth"], "modern", "attributes")

    assert result["chosen"] == "smooth"
    assert result["compared"]["weighted"]["chosen"] == "weighted"  # good too, but gained less
    assert best_recipe(runs, ["weighted"], "modern", "classification")["chosen"] == "modern"
    small = task_study({"modern": 0.50, "weighted": 0.505, "smooth": 0.49})
    assert best_recipe(small, ["weighted", "smooth"], "modern", "attributes")["chosen"] == "modern"


def test_a_task_choice_must_not_harm_team_16() -> None:
    runs = task_study({"modern": 0.50, "smooth": 0.55}, team16=0.3)

    result = best_recipe(runs, ["smooth"], "modern", "attributes")

    assert result["chosen"] == "modern"
    assert "worse on Team 16's attributes" in result["reason"]


def test_the_search_uses_the_better_model_unless_one_is_named() -> None:
    runs = [
        manifest(model, "baseline", 42, score, task=task)
        for model, score in (("a", 0.8), ("b", 0.7))
        for task in ("classification", "attributes")
    ]

    assert search_pair(runs) == ("a_classification_baseline_42", "a_attributes_baseline_42")
    assert search_pair(runs, model_name="b")[0] == "b_classification_baseline_42"
    assert search_pair(runs[1:])[0].startswith("b_")  # a's class run is missing
    with pytest.raises(ValueError, match="no finished modern"):
        search_pair(runs, "modern")
    runs.append(manifest("a", "smooth", 42, 0.6, task="attributes"))
    pair = search_pair(runs, attribute_recipe="smooth")
    assert pair == ("a_classification_baseline_42", "a_attributes_smooth_42")


def test_the_command_reads_one_dataset_version_and_writes_its_choice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = study({"a": [0.84, 0.85, 0.86], "b": [0.75, 0.76, 0.77]})
    for run in [*runs, {**runs[0], "run_name": "old", "dataset_version": "v1"}]:
        (tmp_path / f"{run['run_name']}_manifest.json").write_text(json.dumps(run))
    command = ["compare-recipes", "--checkpoints", str(tmp_path), "--output"]
    output = tmp_path / "results" / "choice.json"

    assert len(finished_runs(tmp_path, "v2")) == 12
    assert main([*command, str(output), "--dataset-version", "v2"]) == 0
    assert json.loads(output.read_text())["chosen"] == "modern"
    assert "chosen recipe: modern" in capsys.readouterr().out
    assert main([*command, str(output), "--dataset-version", "v9"]) == 2
