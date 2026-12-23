"""Regression tests for the evaluation review findings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from object_search.cli import main
from object_search.evaluation.calibration import calibrate, expected_calibration_error


def test_evaluate_reads_classes_from_the_requested_dataset_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "preds.csv").write_text("target,prediction\ntableware_mug,tableware_mug\n")

    code = main(
        ["evaluate", "--predictions", "preds.csv", "--output", "m.json", "--dataset-version", "v2"]
    )

    assert code == 2
    assert "processed/v2/clean.csv" in capsys.readouterr().err


def test_calibration_checks_its_inputs() -> None:
    logits = np.zeros((3, 2))

    with pytest.raises(ValueError, match="3 rows of logits but 2 targets"):
        calibrate(logits, [0, 1])
    with pytest.raises(ValueError, match="rows"):
        expected_calibration_error(np.full((2, 2), 0.5), np.array([0]))
    assert calibrate(logits, [0, 1, 1])["temperature"] > 0  # plain lists are accepted
