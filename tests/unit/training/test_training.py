"""Tests for losses, checkpoints and the training loop with a tiny model (skipped without torch)."""

# ruff: noqa: E402  (the skips below must run before the torch-only imports)
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from object_search.cli import main
from object_search.data.label_space import IGNORE_INDEX, LabelSpace
from object_search.models.checkpoint import CheckpointError, load_model, read_file, sha256_file
from object_search.models.factory import create_model, split_parameters
from object_search.training.losses import attribute_loss, task_loss
from object_search.training.recipe import Recipe, lr_factor
from object_search.training.runner import Experiment, run_experiment, run_files
from training_fixtures import RECIPE, TINY_MODEL, write_training_repo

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
    assert not files.state.exists()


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


def test_an_interrupted_run_resumes_to_the_same_result(root: Path) -> None:
    straight = run_experiment(root, experiment(), root / "straight")

    def stop_after_first_epoch(line: str) -> None:
        if line.startswith("epoch  1"):
            raise Interrupted

    with pytest.raises(Interrupted):
        run_experiment(root, experiment(), root / "resumed", log=stop_after_first_epoch)
    assert run_files(root / "resumed", experiment().name).state.exists()
    torch.manual_seed(999)  # a new session starts with different random numbers
    resumed = run_experiment(root, experiment(), root / "resumed", resume=True)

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

    assert checkpoint["best_val_macro_f1"] == max(scores)
    assert checkpoint["best_epoch"] == scores.index(max(scores)) + 1
    assert len(scores) == min(8, checkpoint["best_epoch"] + 2)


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
def test_mixed_precision_run_on_cuda(root: Path) -> None:
    run = replace(experiment(max_epochs=2), seed=7)

    files = run_experiment(root, run, root / "out", device="cuda")

    assert json.loads(files.manifest.read_text())["device"] == "cuda"
