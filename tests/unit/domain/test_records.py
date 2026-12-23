"""Tests for the typed view of a cleaned annotation row."""

from __future__ import annotations

import math
import re
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from object_search.domain.records import COLUMNS, ImageRecord

VALID_ROW: dict[str, Any] = {
    "image_path": "images/Team16_mug1.jpg",
    "class_label": "tableware_mug",
    "attributes": "color:blue;material:ceramic;condition:new;size:unknown",
    "caption": "A blue and white patterned ceramic mug",
    "split": "train",
    "instance_id": "Team16_tableware_mug_01",
    "extra_attributes": "",
    "off_pool": False,
    "needs_review": False,
    "caption_source": "original",
    "instance_id_source": "derived_block5",
    "original_image_id": "MUG1",
    "raw_class_label": "mug",
}


def make(**overrides: Any) -> ImageRecord:
    return ImageRecord(**{**VALID_ROW, **overrides})


def test_columns_match_what_clean_dataset_writes(repo_root: Path) -> None:
    source = (repo_root / "clean_dataset.py").read_text()
    match = re.search(r"cols = \[(.*?)\]", source, re.S)
    assert match is not None

    assert tuple(re.findall(r"'([^']+)'", match.group(1))) == COLUMNS
    assert len(COLUMNS) == 13


def test_record_is_immutable() -> None:
    record = make()

    with pytest.raises(FrozenInstanceError):
        record.split = "val"  # type: ignore[misc]


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_accepts_known_splits(split: str) -> None:
    assert make(split=split).split == split


def test_rejects_an_unknown_split() -> None:
    with pytest.raises(ValueError, match="split"):
        make(split="validation")


def test_rejects_an_unknown_caption_source() -> None:
    with pytest.raises(ValueError, match="caption_source"):
        make(caption_source="generated")


def test_from_mapping_turns_missing_values_into_none() -> None:
    record = ImageRecord.from_mapping({**VALID_ROW, "original_image_id": math.nan})

    assert record.original_image_id is None
    assert record.image_path == VALID_ROW["image_path"]


def test_from_mapping_reads_an_empty_extra_attributes_cell_as_empty_text() -> None:
    record = ImageRecord.from_mapping({**VALID_ROW, "extra_attributes": math.nan})

    assert record.extra_attributes == ""


def test_from_mapping_rejects_an_empty_required_cell() -> None:
    with pytest.raises(ValueError, match="caption"):
        ImageRecord.from_mapping({**VALID_ROW, "caption": math.nan})


@pytest.mark.parametrize("empty", [None, pd.NA, math.nan])
def test_from_mapping_treats_none_and_pandas_na_as_empty(empty: Any) -> None:
    record = ImageRecord.from_mapping({**VALID_ROW, "original_image_id": empty})
    assert record.original_image_id is None

    with pytest.raises(ValueError, match="class_label"):
        ImageRecord.from_mapping({**VALID_ROW, "class_label": empty})


def test_from_mapping_accepts_numpy_booleans_as_plain_bools() -> None:
    record = ImageRecord.from_mapping({**VALID_ROW, "off_pool": np.bool_(True)})

    assert record.off_pool is True


@pytest.mark.parametrize("value", ["yes", 1, "False"])
def test_rejects_flags_that_are_not_booleans(value: Any) -> None:
    with pytest.raises(ValueError, match="needs_review"):
        make(needs_review=value)


def test_from_mapping_names_missing_columns() -> None:
    row = {k: v for k, v in VALID_ROW.items() if k != "instance_id"}

    with pytest.raises(ValueError, match="instance_id"):
        ImageRecord.from_mapping(row)
