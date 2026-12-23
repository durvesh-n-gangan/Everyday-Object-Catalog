"""The package must rebuild the frozen v1 table exactly from the real data.

v1 was checked cell by cell against clean_dataset.py's own output on 23 Nov 2026 (0 of
11,848 x 13 cells differed) before being frozen in data/processed/v1/clean.csv.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from object_search.data.pipeline import CleanResult, clean_v1, sha256_text, table_to_csv

pytestmark = pytest.mark.data

FROZEN_CLEAN_SHA256 = "a7b6fb308b7260c091b0fb87a598f4e4e41e8c33a79c517aa8f4a59e7b23d380"


@pytest.fixture(scope="module")
def result() -> CleanResult:
    return clean_v1(Path(__file__).resolve().parents[2])


def test_rebuilds_the_frozen_clean_table(result: CleanResult, repo_root: Path) -> None:
    text = table_to_csv(result.table)

    assert sha256_text(text) == FROZEN_CLEAN_SHA256
    assert text == (repo_root / "data" / "processed" / "v1" / "clean.csv").read_text("utf-8")


def test_v1_counts(result: CleanResult) -> None:
    table = result.table

    assert result.input_rows == 11_880
    assert len(table) == 11_848
    assert len(result.dropped_rows) == 32
    assert result.duplicate_plan == ()
    assert table["class_label"].nunique() == 118
    assert table["raw_class_label"].nunique() == 197
    assert table["instance_id"].nunique() == 2_502
    assert table["split"].value_counts().to_dict() == {"train": 9_419, "val": 2_429}
    assert int(table["off_pool"].sum()) == 1_096
    assert int(table["needs_review"].sum()) == 65
    assert result.single_object_classes == ("personal_care_deodorant_stick",)
