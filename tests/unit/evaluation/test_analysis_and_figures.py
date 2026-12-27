"""Tests for the evaluation's numbers, tables and figures, without deep learning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from object_search.data.label_space import (
    LabelSpace,
    build_label_space,
    load_table,
    select_dataset,
)
from object_search.evaluation import analysis
from object_search.evaluation.analysis import (
    Predictions,
    both_models,
    confusions,
    f1_by_size,
    object_halves,
    reliability,
)
from object_search.evaluation.figures import save_figures
from object_search.evaluation.predict import score
from object_search.evaluation.tables import report_tables
from training_fixtures import write_training_repo

MODELS = ("mobilevit_s", "deit_tiny_patch16_224")


class StubRun:
    """A model that gets every third photo wrong; DeiT-Tiny starts one photo later."""

    def __init__(self, root: Path, checkpoint: Path, device: str) -> None:
        self.model_name, self.task, dataset = checkpoint.stem.split("+")[:3]
        self.space = build_label_space(select_dataset(load_table(root, "v1"), dataset))

    def predict(self, photos: pd.DataFrame) -> Predictions:
        if self.task == "attributes":
            colors = {"color": [0] * len(photos)}
            logits = {"color": np.eye(3)[[MODELS.index(self.model_name)] * len(photos)] * 2.0}
            metrics = score(self.task, self.space, colors, colors)
            return Predictions(photos, self.space, logits, metrics)
        targets = np.array(self.space.class_targets(list(photos["class_label"])))
        wrong = np.arange(len(photos)) % 3 == MODELS.index(self.model_name)
        guesses = (targets + wrong) % len(self.space.class_names)
        logits = np.eye(len(self.space.class_names))[guesses] * 2
        metrics = score(self.task, self.space, {"class": guesses}, {"class": targets})
        return Predictions(photos.reset_index(drop=True), self.space, {"class": logits}, metrics)

    def features(self, photos: pd.DataFrame) -> np.ndarray:
        return np.random.default_rng(0).normal(size=(len(photos), 4))

    def heatmaps(self, photos: pd.DataFrame) -> np.ndarray:
        return np.random.default_rng(0).random((len(photos), 7, 7))

    def cpu_latency(self) -> dict[str, float]:
        return {"mean_ms": 12.0}


def runs() -> list[dict[str, Any]]:
    return [
        {
            "run_name": f"{model}+{task}+{dataset}+{seed}",
            "task": task,
            "dataset": dataset,
            "seed": seed,
            "best_epoch": 2,
            "epochs_run": 5,
            "best_val_macro_f1": 0.7 + seed / 1000,
            "recipe": {"recipe": "baseline", "model_name": model},
        }
        for model in MODELS
        for task in ("classification", "attributes")
        for dataset in ("D1", "D2")
        for seed in (42, 43)
    ]


@pytest.mark.parametrize("many_classes", [False, True])
def test_numbers_tables_and_figures_of_the_main_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, many_classes: bool
) -> None:
    root = write_training_repo(tmp_path)
    monkeypatch.setattr(analysis, "LoadedRun", StubRun)

    summary, material = analysis.analyze(root, root, runs(), "baseline", "v1", "val", "cpu")

    assert len(summary["runs"]) == 8
    classes = summary["runs"]["mobilevit_s|classification|D2"]
    assert classes["metrics"]["accuracy"] == pytest.approx(2 / 3)
    assert classes["objects"] == {
        "objects": 6,
        "every_photo_right": 0,
        "some_photos_right": 6,
        "no_photo_right": 0,
        "share_seen_in_at_least_one_photo": 1.0,
    }
    assert sum(pair["photos"] for pair in classes["confusions"]) == 6
    assert summary["transfer"]["mobilevit_s|D1|other_teams"]["photos"] == 9
    found = summary["model_vs_model"]["D2"]
    assert (found["only_a_right"], found["only_b_right"], found["p_value"]) == (6, 6, 1.0)
    assert summary["seeds"]["mobilevit_s|classification"]["seeds"] == 2
    assert classes["f1_by_size"]["few"]["classes"] == 3
    assert set(summary["both_models"]) == {
        f"{task}|{dataset}" for task in ("classification", "attributes") for dataset in ("D1", "D2")
    }

    if many_classes:  # too many for a confusion matrix, so the mistakes are shown as photos
        monkeypatch.setattr("object_search.evaluation.figures.MAX_CONFUSION_CLASSES", 2)
    names = {path.stem for path in save_figures(summary, material, root, tmp_path / "figures")}
    kind = "mistakes" if many_classes else "confusion"
    assert names == {
        "scores",
        "reliability",
        *(f"class_f1_{dataset}" for dataset in ("D1", "D2")),
        *(f"{kind}_{dataset}_{model}" for dataset in ("D1", "D2") for model in MODELS),
        *(f"features_{model}" for model in MODELS),
        *(f"heatmaps_{model}" for model in MODELS),
    }
    tables = report_tables(summary)
    assert "| MobileViT-S | all teams (D2) | 18 | 66.7% |" in tables
    assert tables.count("## ") == 11


def test_two_models_together_follow_the_surer_one() -> None:
    space = LabelSpace(("jug", "mug"), {})
    photos = pd.DataFrame({"class_label": ["jug", "mug", "mug"]})
    a = np.array([[4.0, 0.0], [1.0, 0.0], [5.0, 0.0]])  # right, unsure and wrong, sure and wrong
    b = np.array([[0.0, 1.0], [0.0, 4.0], [0.0, 1.0]])
    found = [Predictions(photos, space, {"class": logits}, {}) for logits in (a, b)]

    assert both_models("classification", found)["metrics"]["accuracy"] == pytest.approx(2 / 3)
    other = Predictions(photos, LabelSpace(("mug", "jug"), {}), {"class": b}, {})
    with pytest.raises(ValueError, match="same labels"):
        both_models("classification", [found[0], other])


def test_classes_are_grouped_by_their_training_photos() -> None:
    labels = ["pen"] * 100 + ["cup"] * 20 + ["comb"] * 19 + ["razor"] * 200
    split = ["train"] * 139 + ["val"] * 200  # validation photos do not count
    rows = pd.DataFrame({"class_label": labels, "split": split})

    found = f1_by_size({"pen": 0.9, "cup": 0.8, "comb": 0.6, "razor": 0.2}, rows)

    assert found["many"] == {"classes": 1, "f1": pytest.approx(0.9)}
    assert found["medium"] == {"classes": 1, "f1": pytest.approx(0.8)}
    assert found["few"] == {"classes": 2, "f1": pytest.approx(0.4)}


def test_attributes_can_come_from_another_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = write_training_repo(tmp_path)
    monkeypatch.setattr(analysis, "LoadedRun", StubRun)
    changed = [
        {**run, "recipe": {**run["recipe"], "recipe": "smooth"}, "best_epoch": 9}
        for run in runs()
        if run["task"] == "attributes"
    ]

    summary, _ = analysis.analyze(
        root, root, runs() + changed, "baseline", "v1", "val", "cpu", "smooth"
    )

    epochs = {key.split("|")[1]: run["best_epoch"] for key, run in summary["runs"].items()}
    assert epochs == {"classification": 2, "attributes": 9}
    assert summary["recipe"] == "baseline for classes, smooth for attributes"


def test_test_photos_get_the_temperature_from_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = write_training_repo(tmp_path)
    path = root / "data" / "processed" / "v1" / "clean.csv"
    table = pd.read_csv(path)
    table.loc[table["instance_id"].str.endswith("_2"), "split"] = "test"
    table.to_csv(path, index=False)
    monkeypatch.setattr(analysis, "LoadedRun", StubRun)
    class_runs = [run for run in runs() if run["task"] == "classification"]

    summary, _ = analysis.analyze(root, root, class_runs, "baseline", "v1", "test", "cpu")

    assert summary["split"] == "test"
    assert summary["runs"]["mobilevit_s|classification|D2"]["calibration"]["temperature"] > 0
    with pytest.raises(ValueError, match="no finished modern runs"):
        analysis.analyze(root, root, runs(), "modern", "v1", "test", "cpu")


def test_no_object_is_in_both_calibration_halves() -> None:
    ids = [f"object{i // 3}" for i in range(30)]
    first = object_halves(ids)

    assert first.sum() == 15
    assert not {i for i, f in zip(ids, first, strict=True) if f} & {
        i for i, f in zip(ids, first, strict=True) if not f
    }


def test_reliability_compares_confidence_with_results() -> None:
    probabilities = np.array([[0.9, 0.1], [0.9, 0.1], [0.4, 0.6], [0.0, 1.0]])

    assert reliability(probabilities, np.array([0, 1, 1, 1])) == [
        (pytest.approx(0.6), 1.0, 1),
        (pytest.approx((0.9 + 0.9 + 1.0) / 3), pytest.approx(2 / 3), 3),
    ]


def test_confusions_are_counted_by_pair() -> None:
    class Found:
        targets = np.array(["a", "a", "b", "c"], dtype=object)
        guesses = np.array(["b", "b", "a", "c"], dtype=object)
        correct = targets == guesses

    assert confusions(Found(), limit=1) == [{"true": "a", "guessed": "b", "photos": 2}]
