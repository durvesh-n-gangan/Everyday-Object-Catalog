"""The package must reproduce the notebook's results from its saved checkpoints (blueprint S7).

This proves the loader, transforms, model factory and metrics match the notebook before any
training time is spent. Expected values come from evaluation_results.json, which the notebook
computed in half precision on a GPU. Half precision here gives the same numbers; full precision
flips a few near-tied photos (2,069 instead of 2,071 correct on D2), so most of these tests need
a GPU, either CUDA or Apple's. The D1 class results are the same in both, and also run on the CPU.
"""

# ruff: noqa: E402  (the skips below must run before the torch-only imports)
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from object_search.data.dataset import PhotoDataset, make_loader
from object_search.data.label_space import build_label_space, load_table, select_dataset
from object_search.evaluation.predict import as_indices, predict, score, selection_score
from object_search.features.transforms import build_transform
from object_search.models.checkpoint import label_space_of, load_model

DEVICE = "cuda" if torch.cuda.is_available() else "mps"

pytestmark = pytest.mark.data
needs_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="the saved results were computed in half precision, which needs a GPU",
)

RESULTS = Path("results_colab") / "DL_project_patched"
TOLERANCE = 0.002


def evaluate_checkpoint(
    root: Path, model_name: str, task: str, dataset: str, device: str
) -> tuple[dict, dict]:
    path = root / RESULTS / f"M2_patched_{model_name}_{task}_{dataset}.pth"
    model, checkpoint = load_model(path)
    table = select_dataset(load_table(root, "v1"), dataset)
    space = build_label_space(table)
    assert space == label_space_of(checkpoint["config"])

    photos = PhotoDataset(
        table[table["split"] == "val"], root, task, space, build_transform(model_name, train=False)
    )
    outputs = predict(
        model.to(device), make_loader(photos, batch_size=32), device, amp=device != "cpu"
    )
    return score(task, space, *as_indices(*outputs)), checkpoint


def saved_result(root: Path, model_name: str, task: str, dataset: str) -> dict[str, float]:
    results = json.loads((root / RESULTS / "evaluation_results.json").read_text())
    return results[f"{model_name}|{task}|{dataset}"]


@pytest.mark.parametrize(
    ("model_name", "dataset", "photos", "device"),
    [
        ("mobilevit_s", "D1", 110, "cpu"),
        ("deit_tiny_patch16_224", "D1", 110, "cpu"),
        # The headline result: 85.3% accuracy, macro-F1 0.751.
        pytest.param("mobilevit_s", "D2", 2_429, DEVICE, marks=needs_gpu),
    ],
)
def test_class_checkpoints_reproduce_the_saved_results(
    repo_root: Path, model_name: str, dataset: str, photos: int, device: str
) -> None:
    metrics, checkpoint = evaluate_checkpoint(
        repo_root, model_name, "classification", dataset, device
    )
    saved = saved_result(repo_root, model_name, "classification", dataset)

    assert metrics["n"] == photos
    assert metrics["accuracy"] == pytest.approx(saved["accuracy"], abs=TOLERANCE)
    assert metrics["macro_f1_all_classes"] == pytest.approx(saved["macro_f1"], abs=TOLERANCE)
    assert metrics["domain_accuracy"] == pytest.approx(saved["superclass_accuracy"], abs=TOLERANCE)
    assert selection_score("classification", metrics) == pytest.approx(
        checkpoint["best_val_macro_f1"], abs=TOLERANCE
    )


@needs_gpu
@pytest.mark.parametrize("model_name", ["mobilevit_s", "deit_tiny_patch16_224"])
def test_attribute_checkpoints_reproduce_the_saved_results(
    repo_root: Path, model_name: str
) -> None:
    metrics, checkpoint = evaluate_checkpoint(repo_root, model_name, "attributes", "D1", DEVICE)
    saved = saved_result(repo_root, model_name, "attributes", "D1")

    for group, result in metrics.items():
        assert result["accuracy"] == pytest.approx(saved[f"{group}_acc"], abs=TOLERANCE)
        assert result["macro_f1"] == pytest.approx(saved[f"{group}_macro_f1"], abs=TOLERANCE)
    assert selection_score("attributes", metrics) == pytest.approx(
        checkpoint["best_val_macro_f1"], abs=TOLERANCE
    )
