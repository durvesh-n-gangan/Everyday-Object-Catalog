"""Tests for recipes, run names, the schedule, early stopping and run planning (no torch needed)."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import pytest

from object_search.cli import main
from object_search.training.recipe import (
    EarlyStopping,
    Recipe,
    label_weights,
    load_recipe,
    logit_offsets,
    lr_factor,
    overfit_epoch,
    run_name,
)
from object_search.training.runner import git_state, pick_device, plan_run, run_files
from training_fixtures import RECIPE, write_training_repo


@pytest.mark.parametrize("suffix", ["", "_modern", "_weighted", "_adjusted", "_smooth"])
def test_both_models_share_one_recipe(repo_root: Path, suffix: str) -> None:
    configs = repo_root / "configs" / "train"
    mobilevit = asdict(load_recipe(configs / f"mobilevit_s{suffix}.toml"))
    deit = asdict(load_recipe(configs / f"deit_tiny{suffix}.toml"))

    assert mobilevit.pop("model_name") == "mobilevit_s"
    assert deit.pop("model_name") == "deit_tiny_patch16_224"
    assert mobilevit == deit


@pytest.mark.parametrize(
    ("name", "setting"),
    [
        ("weighted", "class_weight_power"),
        ("adjusted", "logit_adjustment"),
        ("smooth", "attribute_smoothing"),
    ],
)
def test_a_candidate_changes_one_setting_of_the_modern_recipe(
    repo_root: Path, name: str, setting: str
) -> None:
    configs = repo_root / "configs" / "train"
    modern = asdict(load_recipe(configs / "mobilevit_s_modern.toml"))
    candidate = asdict(load_recipe(configs / f"mobilevit_s_{name}.toml"))

    assert {key for key in modern if modern[key] != candidate[key]} == {"recipe", setting}
    assert modern[setting] == 0 < candidate[setting]


def test_labels_with_few_photos_weigh_more() -> None:
    assert label_weights([100, 25], 0.5) == pytest.approx([2 / 3, 4 / 3])  # square root: twice
    assert label_weights([100, 25], 1.0) == pytest.approx([0.4, 1.6])  # in full: four times
    assert label_weights([100, 25], 0) == [1, 1]
    assert label_weights([4, 0], 0.5) == pytest.approx([2 / 3, 4 / 3])  # no photo counts as one


def test_common_labels_get_a_head_start_in_training() -> None:
    assert logit_offsets([75, 25], 1.0) == pytest.approx([math.log(0.75), math.log(0.25)])
    assert logit_offsets([75, 25], 0.5) == pytest.approx([math.log(0.75) / 2, math.log(0.25) / 2])


def test_a_recipe_rejects_missing_and_misspelled_settings(tmp_path: Path) -> None:
    path = tmp_path / "recipe.toml"
    path.write_text('model_name = "m"\nbatchsize = 4\n')

    with pytest.raises(ValueError, match=r"missing settings \[.*'augment'.*\['batchsize'\]"):
        load_recipe(path)


@pytest.mark.parametrize(
    ("setting", "value"),
    [("batch_size", 0), ("max_epochs", 1.5), ("head_lr", 0), ("label_smoothing", 1.0)]
    + [("layer_decay", 0), ("ema_decay", 1.0), ("recipe", "two words")]
    + [("attribute_smoothing", 1.0), ("class_weight_power", 1.5), ("logit_adjustment", -1)],
)
def test_a_recipe_rejects_unusable_values(setting: str, value: object) -> None:
    with pytest.raises(ValueError, match=setting):
        Recipe(**{**RECIPE, setting: value})


def test_run_names_separate_versions_and_seeds() -> None:
    assert run_name("m", "attributes", "D1", "v1", 42) == "M2_m_attributes_D1_v1"
    assert run_name("m", "attributes", "D1", "v2", 43) == "M2_m_attributes_D1_v2_seed43"
    assert run_name("m", "attributes", "D1", "v2", 43, "modern") == (
        "M2_m_attributes_D1_v2_modern_seed43"
    )


def test_schedule_warms_up_then_follows_a_cosine() -> None:
    factors = [lr_factor(step, warmup_steps=10, total_steps=30) for step in range(31)]

    assert factors[0] == pytest.approx(0.01)
    assert factors[10] == pytest.approx(1.0)
    assert factors[20] == pytest.approx(0.5)
    assert factors[30] == pytest.approx(0.0)
    assert factors[:11] == sorted(factors[:11])
    assert factors[10:] == sorted(factors[10:], reverse=True)


def test_early_stopping_ends_at_best_plus_patience() -> None:
    stopper = EarlyStopping(patience=2)
    scores = [0.2, 0.5, 0.4, 0.5, 0.9]  # an equal score is not an improvement

    epochs = []
    for epoch, value in enumerate(scores, start=1):
        if stopper.should_stop:
            break
        stopper.update(epoch, value, val_loss=1.0)
        epochs.append(epoch)

    assert epochs == [1, 2, 3, 4]
    assert (stopper.best_epoch, stopper.best_score) == (2, 0.5)


def test_early_stopping_waits_while_validation_loss_still_falls() -> None:
    stopper = EarlyStopping(patience=2)
    epochs = [(0.5, 1.0), (0.4, 0.9), (0.4, 0.8), (0.4, 0.8), (0.4, 0.9)]

    stops = []
    for epoch, (score, val_loss) in enumerate(epochs, start=1):
        stopper.update(epoch, score, val_loss)
        stops.append(stopper.should_stop)

    assert stops == [False, False, False, False, True]  # the loss last fell in epoch 3
    assert (stopper.best_epoch, stopper.best_score) == (1, 0.5)  # still chosen by score


def test_overfitting_starts_where_validation_loss_rises_over_ten_percent() -> None:
    assert overfit_epoch([4.0, 2.0, 2.1, 2.2, 2.3, 1.9]) == 5
    assert overfit_epoch([4.0, 2.0, 2.1, 1.9]) is None
    assert overfit_epoch([]) is None


def test_plan_never_replaces_a_run_unless_told_to(tmp_path: Path) -> None:
    files = run_files(tmp_path, "run")
    assert plan_run(files, resume=False, overwrite=False) == "start"
    assert plan_run(files, resume=True, overwrite=False) == "start"

    files.state.touch()
    assert plan_run(files, resume=True, overwrite=False) == "resume"
    with pytest.raises(FileExistsError, match="--resume or --overwrite"):
        plan_run(files, resume=False, overwrite=False)

    files.manifest.touch()
    assert plan_run(files, resume=True, overwrite=False) == "done"
    assert plan_run(files, resume=False, overwrite=True) == "start"
    with pytest.raises(FileExistsError, match="already trained"):
        plan_run(files, resume=False, overwrite=False)


def test_device_choice() -> None:
    assert pick_device("auto", cuda_available=True) == "cuda"
    assert pick_device("auto", cuda_available=False) == "cpu"
    assert pick_device("cpu", cuda_available=True) == "cpu"
    with pytest.raises(ValueError, match="no CUDA GPU"):
        pick_device("cuda", cuda_available=False)


def test_git_state_is_empty_outside_a_checkout(tmp_path: Path) -> None:
    assert git_state(tmp_path) == {"commit": None, "uncommitted_changes": None}


def test_a_finished_run_is_skipped_and_errors_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(write_training_repo(tmp_path))
    arguments = [
        "train", "--config", "recipe.toml", "--task", "attributes", "--dataset", "D1",
        "--dataset-version", "v1", "--output-dir", "out",
    ]  # fmt: skip
    files = run_files(Path("out"), "M2_test_resnet_attributes_D1_v1")
    files.manifest.parent.mkdir()
    files.manifest.touch()

    assert main([*arguments, "--resume"]) == 0
    assert "already finished" in capsys.readouterr().out
    assert main(arguments) == 2
    assert "already trained" in capsys.readouterr().err
    assert main([*arguments, "--epochs", "0"]) == 2
    assert "max_epochs" in capsys.readouterr().err
