"""Tests for `objsearch evaluate`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from object_search.cli import main


def write_inputs(tmp_path: Path, predictions: str) -> tuple[Path, Path]:
    clean = tmp_path / "clean.csv"
    clean.write_text("class_label\ntableware_mug\ntableware_cup\nfootwear_sneakers\n")
    preds = tmp_path / "preds.csv"
    preds.write_text(predictions)
    return clean, preds


def test_writes_classification_and_object_metrics(tmp_path: Path) -> None:
    clean, preds = write_inputs(
        tmp_path,
        "target,prediction,instance_id\n"
        "tableware_mug,tableware_mug,o1\n"
        "tableware_mug,tableware_cup,o1\n"
        "tableware_cup,tableware_cup,o2\n",
    )
    output = tmp_path / "metrics.json"

    code = main(
        ["evaluate", "--predictions", str(preds), "--output", str(output),
         "--dataset-version", "v1", "--classes-from", str(clean)]
    )  # fmt: skip

    assert code == 0
    document = json.loads(output.read_text())
    assert document["dataset_version"] == "v1"
    assert document["metrics"]["classification"]["classes"] == 3
    assert document["metrics"]["classification"]["accuracy"] == pytest.approx(2 / 3)
    assert document["metrics"]["objects"]["some_photos_right"] == 1


def test_reports_missing_columns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean, preds = write_inputs(tmp_path, "target\ntableware_mug\n")

    code = main(
        ["evaluate", "--predictions", str(preds), "--output", str(tmp_path / "m.json"),
         "--dataset-version", "v1", "--classes-from", str(clean)]
    )  # fmt: skip

    assert code == 2
    assert "missing columns" in capsys.readouterr().err
