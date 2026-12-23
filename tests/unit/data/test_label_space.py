"""Tests for class lists, attribute values and dataset selection (no torch needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from object_search.data.contracts import check_clean_table
from object_search.data.label_space import (
    IGNORE_INDEX,
    LabelSpace,
    build_label_space,
    load_table,
    select_dataset,
)
from object_search.domain.records import SPLITS
from training_fixtures import training_table, write_training_repo


def test_attribute_values_come_only_from_well_supported_train_photos() -> None:
    table = training_table()
    rare = table["image_path"].str.contains("mug_1_0")  # 2 train photos: below the minimum of 5
    val_only = table["split"] == "val"
    table.loc[rare, "attributes"] = "color:gold;material:unknown"
    table.loc[val_only, "attributes"] = "color:violet;size:small"

    space = build_label_space(table)

    assert space.class_names == ("kitchen_jug", "tableware_cup", "tableware_mug")
    assert dict(space.attributes) == {"color": ("blue", "green", "red")}


def test_attribute_targets_ignore_values_the_model_does_not_predict() -> None:
    space = LabelSpace(("a",), {"color": ("blue", "red"), "size": ("small",)})

    assert space.attribute_targets("color:red;material:wood;size:small") == [1, 0]
    assert space.attribute_targets("color:gold;size:unknown") == [IGNORE_INDEX, IGNORE_INDEX]
    assert space.attribute_targets("") == [IGNORE_INDEX, IGNORE_INDEX]


def test_class_targets_reject_an_unknown_class() -> None:
    space = LabelSpace(("a", "b"), {})

    assert space.class_targets(["b", "a"]) == [1, 0]
    with pytest.raises(ValueError, match="not in the label space"):
        space.class_targets(["c"])


def test_load_table_drops_the_excluded_photos(tmp_path: Path) -> None:
    table = load_table(write_training_repo(tmp_path), "v1")

    assert len(table) == len(training_table()) - 1
    assert "images/Team2_kitchen_jug_1_0.png" not in set(table["image_path"])


def test_load_table_keeps_an_excluded_photo_once_it_is_corrected(tmp_path: Path) -> None:
    root = write_training_repo(tmp_path)
    corrected = training_table()  # nothing is flagged for review any more
    (root / "data/processed/v2").mkdir()
    corrected.to_csv(root / "data/processed/v2/clean.csv", index=False)

    assert len(load_table(root, "v2")) == len(corrected)


def test_d1_is_the_team16_subset() -> None:
    table = training_table()

    d1 = select_dataset(table, "D1")

    assert len(d1) == len(table) // 2
    assert d1["image_path"].str.startswith("images/Team16_").all()
    assert select_dataset(table, "D2") is table
    with pytest.raises(ValueError, match="dataset must be"):
        select_dataset(table, "D3")


@pytest.mark.data
def test_real_v1_label_spaces_match_the_notebook(repo_root: Path) -> None:
    table = load_table(repo_root, "v1")
    d1 = select_dataset(table, "D1")

    check_clean_table(table, SPLITS)  # the check every training run starts with
    assert len(table) == 11_845
    assert (table["split"] == "val").sum() == 2_429
    assert len(build_label_space(table).class_names) == 118
    assert len(build_label_space(d1).class_names) == 10
    assert "size" not in build_label_space(d1).attributes  # Team16 never labeled it
