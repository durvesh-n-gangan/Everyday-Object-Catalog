"""Train tiny models once, then evaluate, index and search them (skipped without torch)."""

# ruff: noqa: E402  (the skips below must run before the torch-only imports)
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")


from fastapi.testclient import TestClient
from PIL import Image

from helpers import REFERENCE_HEADERS
from object_search.cli import main
from object_search.evaluation.tables import report_tables
from object_search.retrieval import clip_encoder
from object_search.retrieval.index import build_index, load_index, save_index
from object_search.serving.api import create_app
from object_search.serving.catalog import Catalog, open_photo
from object_search.training.recipe import Recipe
from object_search.training.runner import Experiment, run_experiment
from search_fixtures import StubClip
from training_fixtures import RECIPE, TINY_MODEL, write_training_repo

MODELS = (TINY_MODEL, "test_efficientnet")


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repository with the 8 main runs and a second seed, all tiny."""
    root = write_training_repo(tmp_path_factory.mktemp("project"))
    words = REFERENCE_HEADERS["class_mapping.csv"] + "pitcher,kitchen_jug,False,False,test\n"
    (root / "data" / "reference" / "class_mapping.csv").write_text(words)
    runs = [
        (model, task, dataset, 42)
        for model in MODELS
        for task in ("classification", "attributes")
        for dataset in ("D1", "D2")
    ]
    for model, task, dataset, seed in [*runs, *((m, "classification", "D2", 43) for m in MODELS)]:
        epochs = 6 if (model, dataset) == (TINY_MODEL, "D2") else 1
        recipe = Recipe(**{**RECIPE, "model_name": model, "max_epochs": epochs, "patience": 6})
        experiment = Experiment(recipe, task, dataset, "v1", seed, pretrained=False)
        run_experiment(root, experiment, root / "runs", log=lambda line: None)
    return root


@pytest.fixture(autouse=True)
def in_the_project(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(project)
    monkeypatch.setattr(clip_encoder, "load_clip", lambda *_, **__: StubClip())


@pytest.fixture(scope="module")
def index_dir(project: Path) -> Path:
    runs = [
        project / "runs" / f"M2_{TINY_MODEL}_{t}_D2_v1.pth"
        for t in ("classification", "attributes")
    ]
    index = build_index(project, *runs, "v1", "val", clip=StubClip())
    save_index(index, project / "index")
    return project / "index"


ANALYZE = ["analyze", "--checkpoints", "runs", "--dataset-version", "v1", "--device", "cpu"]
BUILD = ["build-index", "--checkpoints", "runs", "--dataset-version", "v1", "--device", "cpu"]


def test_analyze_writes_tables_and_figures_once(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*ANALYZE, "--output", "results"]) == 0

    summary = json.loads((project / "results" / "summary.json").read_text())["metrics"]
    assert len(summary["runs"]) == 8
    classes = summary["runs"][f"{TINY_MODEL}|classification|D2"]
    assert classes["metrics"]["n"] == 18 and classes["objects"]["objects"] == 6
    assert set(classes["class_f1"]) == {"kitchen_jug", "tableware_cup", "tableware_mug"}
    assert classes["calibration"]["temperature"] > 0
    assert set(summary["model_vs_model"]) == {"D1", "D2"}
    assert summary["seeds"][f"{TINY_MODEL}|classification"]["seeds"] == 2
    assert summary["transfer"][f"{TINY_MODEL}|D1|other_teams"]["photos"] == 9
    names = {path.stem for path in (project / "results").glob("*.png")}
    assert {"scores", "reliability", "class_f1_D1", "class_f1_D2"} <= names
    assert {f"confusion_D2_{model}" for model in MODELS} <= names
    assert {f"features_{model}" for model in MODELS} <= names
    assert {f"heatmaps_{model}" for model in MODELS} <= names
    assert set(summary["both_models"]) == {
        f"{task}|{data}" for task in ("classification", "attributes") for data in ("D1", "D2")
    }
    tables = (project / "results" / "summary.md").read_text()
    assert tables == report_tables(summary)
    assert "Physical objects never seen in training" in tables

    capsys.readouterr()
    assert main([*ANALYZE, "--output", "results"]) == 2
    assert "scored once" in capsys.readouterr().err


def test_analyze_needs_finished_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*ANALYZE, "--output", "none", "--recipe", "modern"]) == 2
    assert "no finished modern runs" in capsys.readouterr().err


def test_an_index_comes_back_the_same_from_disk(project: Path, index_dir: Path) -> None:
    index = load_index(index_dir)

    assert len(index.photos) == 18
    assert index.clip_vectors.shape == (18, 2)
    np.testing.assert_allclose(index.probabilities.class_probs.sum(1), 1, rtol=1e-5)
    assert index.manifest["class_names"] == ["kitchen_jug", "tableware_cup", "tableware_mug"]
    with pytest.raises(FileNotFoundError, match="build-index"):
        load_index(project / "nowhere")


def test_the_index_is_rebuilt_only_when_its_source_changes(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    command = [*BUILD, "--output", "again", "--no-clip"]
    assert main([*command, "--model", TINY_MODEL]) == 0
    assert "18 val photos indexed" in capsys.readouterr().out
    assert main([*command, "--model", TINY_MODEL]) == 0
    assert "up to date" in capsys.readouterr().out
    assert main([*command, "--model", MODELS[1]]) == 0
    assert MODELS[1] in capsys.readouterr().out
    assert main([*command, "--model", "unknown"]) == 2
    assert main([*command[:-1], "--model", MODELS[1]]) == 0  # now with CLIP
    assert load_index(project / "again").clip_vectors is not None


def test_predict_describes_a_photo_of_any_size(index_dir: Path) -> None:
    catalog = Catalog.load(index_dir, Path("runs"))
    large = open_photo("images/Team2_kitchen_jug_3_0.png").resize((500, 300))

    found = catalog.predict(large)

    assert found.classes[0][0] == "kitchen_jug"
    assert sum(share for _, share in found.classes) == pytest.approx(1, abs=1e-5)
    assert found.attributes["color"][0] == "red"


def test_search_and_predict_commands(
    project: Path, index_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    search = ["search", "red", "jug", "--index", str(index_dir)]
    assert main([*search, "--top", "2", "--output", "found.png"]) == 0
    assert capsys.readouterr().out.count("kitchen_jug") == 2
    assert (project / "found.png").read_bytes().startswith(b"\x89PNG")
    assert main([*search, "--top", "0"]) == 2

    predict = ["predict", "--index", str(index_dir), "--checkpoints", "runs"]
    assert main([*predict, "images/Team2_kitchen_jug_3_0.png"]) == 0
    assert "object: jug" in capsys.readouterr().out
    assert main([*predict, "recipe.toml"]) == 2
    assert "not a photo" in capsys.readouterr().err
    assert main([*predict, "missing.png"]) == 2


def test_an_index_refuses_other_models(project: Path, index_dir: Path) -> None:
    others = project / "others"
    others.mkdir()
    for task in ("classification", "attributes"):
        changed = (project / "runs" / f"M2_{TINY_MODEL}_{task}_D1_v1.pth").read_bytes()
        (others / f"M2_{TINY_MODEL}_{task}_D2_v1.pth").write_bytes(changed)

    with pytest.raises(ValueError, match="SHA-256"):
        Catalog.load(index_dir, others)


def test_the_api_answers_with_real_checkpoints(project: Path, index_dir: Path) -> None:
    catalog = Catalog.load(index_dir, project / "runs")
    row = catalog.index.photos.iloc[0]
    photo = Image.open(project / row["image_path"]).convert("RGB").resize((640, 480))
    upload = io.BytesIO()
    photo.save(upload, "PNG")

    with TestClient(create_app(catalog, project), "http://127.0.0.1") as client:
        answer = client.post("/v1/predict", files={"image": upload.getvalue()}).json()
        fields = {"class_label": row["class_label"]}
        found = client.post("/v1/search", json={"fields": fields, "k": 1}).json()["results"][0]
        image = client.get(f"/v1/images/{found['image_id']}")

    # The photo is shrunk to the training size, like every photo of the dataset.
    expected = catalog.predict(photo)
    assert [guess["class_label"] for guess in answer["top_k"]] == [c for c, _ in expected.classes]
    assert answer["confidence"] == pytest.approx(expected.classes[0][1])
    assert answer["models"]["classification"] == f"M2_{TINY_MODEL}_classification_D2_v1"
    assert image.status_code == 200
