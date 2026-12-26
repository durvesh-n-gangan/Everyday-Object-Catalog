"""The committed v2 dataset must be exactly what the pipeline builds from data/reference/."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from object_search.cli import main
from object_search.data.label_space import (
    ATTRIBUTE_GROUPS,
    DATASETS,
    build_label_space,
    load_table,
    parse_attributes,
    select_dataset,
)
from object_search.domain.records import SPLITS

FILES = ("clean.csv", "photo_ids.csv", "split_change.md")
# One object keeps one value of each attribute, except here: the plate is purple in one photo, and
# one plate of a white set is broken in one photo.
MIXED = {
    ("color", "Team16_tableware_plate_07"),
    ("condition", "Team16_tableware_plate_13"),
}
# The words the course sheet allows (Milestone 1, attributes.yaml).
ALLOWED = {
    "condition": {"new", "used", "broken", "unknown"},
    "size": {"small", "medium", "large", "unknown"},
}


@pytest.mark.data
def test_the_released_v2_matches_a_fresh_build(repo_root: Path, tmp_path: Path) -> None:
    released = repo_root / "data" / "processed" / "v2"

    code = main(
        ["clean", "--root", str(repo_root), "--version", "v2", "--write", "--output", str(tmp_path)]
    )

    assert code == 0
    for name in FILES:
        assert (tmp_path / name).read_bytes() == (released / name).read_bytes(), name


@pytest.mark.data
def test_photos_of_one_object_have_the_same_attributes(repo_root: Path) -> None:
    table = load_table(repo_root, "v2")
    values = pd.DataFrame(table["attributes"].map(parse_attributes).tolist())

    counts = values.groupby(table["instance_id"]).nunique()

    assert {(key, name) for key in counts for name in counts.index[counts[key] > 1]} == MIXED


@pytest.mark.data
def test_every_class_can_be_trained_chosen_and_tested(repo_root: Path) -> None:
    table = load_table(repo_root, "v2")

    for dataset in DATASETS:
        photos = select_dataset(table, dataset)
        splits = photos.groupby("class_label")["split"].agg(set)
        assert all(found == SPLITS for found in splits), dataset
        assert tuple(build_label_space(photos).attributes) == ATTRIBUTE_GROUPS, dataset


@pytest.mark.data
def test_condition_and_size_use_only_the_words_of_the_course_sheet(repo_root: Path) -> None:
    table = load_table(repo_root, "v2")
    values = pd.DataFrame(table["attributes"].map(parse_attributes).tolist())

    assert {key: set(values[key]) for key in ALLOWED} == ALLOWED
