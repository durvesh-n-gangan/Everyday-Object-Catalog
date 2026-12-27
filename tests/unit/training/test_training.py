"""Tests for losses, checkpoints and the training loop with a tiny model (skipped without torch)."""

# ruff: noqa: E402  (the skips below must run before the torch-only imports)
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from PIL import Image

from object_search.cli import main
from object_search.data.label_space import IGNORE_INDEX, LabelSpace
from object_search.features.transforms import build_transform
from object_search.models.checkpoint import (
    CheckpointError,
    load_model,
    read_file,
    save_file,
    sha256_file,
)
from object_search.models.factory import create_model, parameter_groups, split_parameters
from object_search.training.losses import attribute_loss, shift_logits, task_loss
from object_search.training.recipe import EarlyStopping, Recipe, label_weights, lr_factor
from object_search.training.runner import Experiment, run_experiment, run_files
from training_fixtures import (
    ADJUSTED,
    MODERN,
    RECIPE,
    SMOOTH,
    TINY_MODEL,
    WEIGHTED,
    write_training_repo,
)

SPACE = LabelSpace(("a", "b", "c"), {"color": ("blue", "red"), "size": ("large", "small")})


class Interrupted(Exception):
    """Stands in for a lost Colab session."""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return write_training_repo(tmp_path)


def experiment(task: str = "classification", dataset: str = "D2", **settings: object) -> Experiment:
    recipe = Recipe(**{**RECIPE, **settings})
    return Experiment(recipe, task, dataset, "v1", pretrained=False)


def test_attribute_loss_ignores_masked_labels() -> None:
    logits = {"color": torch.tensor([[2.0, 0.0], [0.0, 3.0]]), "size": torch.randn(2, 2)}
    targets = torch.tensor([[0, IGNORE_INDEX], [IGNORE_INDEX, IGNORE_INDEX]])

    loss = attribute_loss(logits, targets)

    assert loss.item() == pytest.approx(
        torch.nn.functional.cross_entropy(logits["color"][:1], torch.tensor([0])).item()
    )


def test_a_fully_masked_batch_still_allows_backward() -> None:
    logits = {"color": torch.randn(2, 2, requires_grad=True)}

    loss = attribute_loss(logits, torch.full((2, 1), IGNORE_INDEX))
    loss.backward()

    assert loss.item() == 0.0
    assert torch.equal(logits["color"].grad, torch.zeros(2, 2))


def test_class_loss_applies_label_smoothing() -> None:
    logits, targets = torch.tensor([[5.0, 0.0, 0.0]]), torch.tensor([[0]])

    plain = task_loss("classification", logits, targets)

    assert task_loss("classification", logits, targets, label_smoothing=0.1) > plain


def test_weights_make_mistakes_on_rare_labels_cost_more() -> None:
    logits = torch.tensor([[2.0, 0.0], [2.0, 0.0]])  # both guessed as label 0
    targets = torch.tensor([0, 1])
    plain = task_loss("classification", logits, targets)
    weights = {"class": torch.tensor([0.5, 1.5]), "color": torch.tensor([0.5, 1.5])}

    weighted = task_loss("classification", logits, targets, weights=weights)
    losses = torch.nn.functional.cross_entropy(logits, targets, reduction="none")

    assert weighted.item() == pytest.approx(((0.5 * losses[0] + 1.5 * losses[1]) / 2).item())
    assert weighted > plain
    # The attribute loss takes the weights of its own group, and smoothing, in the same way.
    by_group = attribute_loss({"color": logits}, targets.reshape(-1, 1), weights=weights)
    assert by_group.item() == pytest.approx(weighted.item())
    smooth = attribute_loss({"color": logits}, targets.reshape(-1, 1), label_smoothing=0.1)
    expected = task_loss("classification", logits, targets, label_smoothing=0.1)
    assert smooth.item() == pytest.approx(expected.item())


@pytest.mark.parametrize("task", ["classification", "attributes"])
def test_a_weighted_run_counts_only_its_training_photos(root: Path, task: str) -> None:
    path = root / "data" / "processed" / "v1" / "clean.csv"
    table = pd.read_csv(path)
    # Two of the four red training objects leave; validation still has as many red as others.
    gone = (table["class_label"] == "kitchen_jug") & table["instance_id"].str.endswith("_2")
    table[~gone].to_csv(path, index=False)

    files, plain = (
        run_experiment(
            root,
            experiment(task, **{**settings, "batch_size": 8}),
            root / "out",
            log=lambda _: None,
        )
        for settings in (WEIGHTED, MODERN)
    )

    manifest = json.loads(files.manifest.read_text())
    weights = manifest["label_weights"]["class" if task == "classification" else "color"]
    rare = 0 if task == "classification" else 2  # jug; or blue, green, red
    counts = [12, 12, 12]
    counts[rare] = 5  # six, less the photo excluded as mislabeled
    assert weights == pytest.approx(label_weights(counts, 0.5))
    assert json.loads(plain.manifest.read_text())["label_weights"] is None


def test_the_plain_losses_stay_comparable(root: Path) -> None:
    """A tiny learning rate leaves both models as they started, so only the loss can differ."""
    still = {"head_lr": 1e-12, "backbone_lr": 1e-12, "max_epochs": 1, "batch_size": 8}
    path = root / "data" / "processed" / "v1" / "clean.csv"
    table = pd.read_csv(path)
    gone = (table["class_label"] == "kitchen_jug") & table["instance_id"].str.endswith("_2")
    table[~gone].to_csv(path, index=False)
    first = {}
    for settings in (MODERN, WEIGHTED, ADJUSTED):
        run = experiment(**{**settings, **still})
        files = run_experiment(root, run, root / "out", log=lambda line: None)
        first[settings["recipe"]] = json.loads(files.history.read_text())["metrics"]["epochs"][0]

    for recipe in ("weighted", "adjusted"):
        assert first[recipe]["train_loss"] != pytest.approx(first["modern"]["train_loss"])
        for name in ("train_loss_plain", "val_loss"):
            assert first[recipe][name] == pytest.approx(first["modern"][name], rel=1e-5)


def test_a_head_start_is_added_to_the_scores_of_the_right_output() -> None:
    logits = torch.zeros(2, 2)
    offsets = {"class": torch.tensor([1.0, 0.0]), "color": torch.tensor([0.0, 2.0])}

    assert shift_logits(logits, offsets).tolist() == [[1, 0], [1, 0]]
    assert shift_logits({"color": logits}, offsets)["color"].tolist() == [[0, 2], [0, 2]]


def test_schedule_matches_the_notebooks_torch_schedulers() -> None:
    warmup, total = 5, 20
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    notebook = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total - warmup),
        ],
        milestones=[warmup],
    )
    for step in range(total):
        assert lr_factor(step, warmup, total) == pytest.approx(notebook.get_last_lr()[0], abs=1e-6)
        optimizer.step()
        notebook.step()


@pytest.mark.parametrize("task", ["classification", "attributes"])
def test_only_the_new_head_is_in_the_head_group(task: str) -> None:
    model = create_model(TINY_MODEL, task, SPACE, pretrained=False)

    backbone, head = split_parameters(model, task)

    assert len(backbone) + len(head) == len(list(model.parameters()))
    outputs = 3 if task == "classification" else 2
    assert {parameter.shape[0] for parameter in head} == {outputs}


@pytest.mark.parametrize("task", ["classification", "attributes"])
def test_layer_decay_slows_earlier_layers_and_keeps_every_parameter(task: str) -> None:
    model = create_model("deit_tiny_patch16_224", task, SPACE, pretrained=False)
    rates = {"backbone_lr": 0.1, "head_lr": 1.0, "weight_decay": 0.05}

    plain = parameter_groups(model, task, **rates)
    groups = parameter_groups(model, task, **rates, layer_decay=0.5)

    assert [group["lr"] for group in plain] == [0.1, 1.0]
    assert groups[-1]["lr"] == 1.0  # the head
    assert max(group["lr"] for group in groups[:-1]) == pytest.approx(0.1)  # the last layer
    grouped = [id(p) for group in groups for p in group["params"]]
    assert sorted(grouped) == sorted(id(p) for p in model.parameters())
    network = model if task == "classification" else model.backbone
    lr = {id(p): group["lr"] for group in groups for p in group["params"]}
    decay = {id(p): group["weight_decay"] for group in groups for p in group["params"]}
    first, last = network.blocks[0].attn.qkv.weight, network.blocks[-1].attn.qkv.weight
    assert lr[id(network.patch_embed.proj.weight)] < lr[id(first)] < lr[id(last)] <= 0.1
    assert decay[id(network.pos_embed)] == 0 and decay[id(first)] == 0.05


def test_strong_augmentation_changes_photos_but_never_validation() -> None:
    photo = Image.new("RGB", (96, 96), "red")
    photo.paste("white", (10, 20, 40, 70))
    strong = build_transform(TINY_MODEL, train=True, input_size=32, augment="strong")
    checked = build_transform(TINY_MODEL, train=False, input_size=32, augment="strong")

    assert not torch.equal(strong(photo), strong(photo))
    assert torch.equal(checked(photo), checked(photo))
    with pytest.raises(ValueError, match="augment must be one of"):
        build_transform(TINY_MODEL, train=True, augment="wild")


@pytest.mark.parametrize(
    ("task", "dataset"), [("classification", "D2"), ("attributes", "D2"), ("classification", "D1")]
)
def test_a_run_writes_a_checkpoint_history_and_manifest(
    root: Path, task: str, dataset: str
) -> None:
    files = run_experiment(root, experiment(task, dataset, max_epochs=1), root / "out")

    history = json.loads(files.history.read_text())
    manifest = json.loads(files.manifest.read_text())
    assert history["dataset_version"] == manifest["dataset_version"] == "v1"
    assert [epoch["epoch"] for epoch in history["metrics"]["epochs"]] == [1]
    assert manifest["checkpoint_sha256"] == sha256_file(files.checkpoint)
    assert manifest["photos"] == (
        {"train": 35, "val": 18} if dataset == "D2" else {"train": 18, "val": 9}
    )
    assert manifest["environment"]["torch"]["version"] == torch.__version__
    assert files.curves.read_bytes().startswith(b"\x89PNG")
    assert not files.state.exists()


def test_training_loss_is_also_recorded_without_label_smoothing(root: Path) -> None:
    def losses(task: str) -> dict:
        files = run_experiment(root, experiment(task, max_epochs=1), root / "out")
        return read_file(files.checkpoint)["history"][0]

    classes, attributes = losses("classification"), losses("attributes")

    assert classes["train_loss_plain"] != classes["train_loss"]
    assert attributes["train_loss_plain"] == attributes["train_loss"]  # never smoothed


def test_a_saved_checkpoint_rebuilds_the_same_model(root: Path) -> None:
    files = run_experiment(root, experiment("attributes", max_epochs=1), root / "out")
    photos = torch.rand(2, 3, 32, 32)

    first, checkpoint = load_model(files.checkpoint, sha256_file(files.checkpoint))
    second, _ = load_model(files.checkpoint)

    assert checkpoint["config"]["data_md5"]
    assert not first.training
    weights = first.state_dict()
    assert all(torch.equal(weights[k], v) for k, v in checkpoint["state_dict"].items())
    assert torch.equal(first(photos)["color"], second(photos)["color"])
    with pytest.raises(CheckpointError, match="SHA-256"):
        load_model(files.checkpoint, "0" * 64)


@pytest.mark.parametrize(
    "settings", [RECIPE, MODERN, WEIGHTED, ADJUSTED], ids=lambda settings: settings["recipe"]
)
def test_an_interrupted_run_resumes_to_the_same_result(root: Path, settings: dict) -> None:
    run = experiment(**settings)
    straight = run_experiment(root, run, root / "straight")

    def stop_after_first_epoch(line: str) -> None:
        if line.startswith("epoch  1"):
            raise Interrupted

    with pytest.raises(Interrupted):
        run_experiment(root, run, root / "resumed", log=stop_after_first_epoch)
    assert run_files(root / "resumed", run.name).state.exists()
    torch.manual_seed(999)  # a new session starts with different random numbers
    resumed = run_experiment(root, run, root / "resumed", resume=True)

    a, b = read_file(straight.checkpoint), read_file(resumed.checkpoint)
    assert len(a["history"]) == 3
    assert a["history"] == b["history"]
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])


def test_resume_refuses_changed_settings(root: Path) -> None:
    def stop(line: str) -> None:
        if line.startswith("epoch"):
            raise Interrupted

    with pytest.raises(Interrupted):
        run_experiment(root, experiment(), root / "out", log=stop)

    with pytest.raises(ValueError, match=r"settings changed: \['batch_size'\]"):
        run_experiment(root, experiment(batch_size=5), root / "out", resume=True)


def test_resume_refuses_a_run_from_before_the_plain_training_loss(root: Path) -> None:
    def stop(line: str) -> None:
        if line.startswith("epoch"):
            raise Interrupted

    with pytest.raises(Interrupted):
        run_experiment(root, experiment(), root / "out", log=stop)
    path = run_files(root / "out", experiment().name).state
    state = read_file(path)
    del state["history"][0]["train_loss_plain"]
    save_file(path, state)

    with pytest.raises(ValueError, match="older training code"):
        run_experiment(root, experiment(), root / "out", resume=True)


def test_an_interrupted_overwrite_is_not_mistaken_for_a_finished_run(root: Path) -> None:
    run_experiment(root, experiment(max_epochs=1), root / "out")

    def stop(line: str) -> None:
        if line.startswith("epoch"):
            raise Interrupted

    with pytest.raises(Interrupted):
        run_experiment(root, experiment(), root / "out", overwrite=True, log=stop)
    files = run_experiment(root, experiment(), root / "out", resume=True)

    assert json.loads(files.manifest.read_text())["epochs_run"] == 3


def test_the_best_epoch_is_saved_not_the_last(root: Path) -> None:
    files = run_experiment(root, experiment(max_epochs=8, patience=2), root / "out")
    checkpoint = read_file(files.checkpoint)
    scores = [epoch["selection_score"] for epoch in checkpoint["history"]]
    stopper = EarlyStopping(patience=2)
    stops = []
    for entry in checkpoint["history"]:
        stopper.update(entry["epoch"], entry["selection_score"], entry["val_loss"])
        stops.append(stopper.should_stop)

    assert checkpoint["best_val_macro_f1"] == max(scores)
    assert checkpoint["best_epoch"] == scores.index(max(scores)) + 1
    assert not any(stops[:-1])
    assert stops[-1] or len(scores) == 8


def test_a_diverging_run_fails_loudly(root: Path) -> None:
    with pytest.raises(FloatingPointError, match="training loss became"):
        run_experiment(
            root,
            experiment(head_lr=1e38, backbone_lr=1e38, clip_norm=1e38),
            root / "out",
        )


def test_train_command_runs_end_to_end(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(root)

    code = main(
        ["train", "--config", "recipe.toml", "--task", "classification", "--dataset", "D1",
         "--dataset-version", "v1", "--epochs", "1", "--seed", "43", "--output-dir", "out",
         "--device", "cpu", "--no-pretrained"]
    )  # fmt: skip

    assert code == 0
    assert "best epoch 1" in capsys.readouterr().out
    assert (root / "out" / "M2_test_resnet_classification_D1_v1_seed43.pth").exists()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize(
    "settings", [RECIPE, WEIGHTED, ADJUSTED, SMOOTH], ids=lambda s: s["recipe"]
)
@pytest.mark.parametrize("task", ["classification", "attributes"])
def test_mixed_precision_run_on_cuda(root: Path, task: str, settings: dict) -> None:
    run = replace(experiment(task, **{**settings, "max_epochs": 2}), seed=7)

    files = run_experiment(root, run, root / "out", device="cuda")

    assert json.loads(files.manifest.read_text())["device"] == "cuda"
