"""Tests for mapping raw labels to classes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from object_search.data.contracts import DataContractError
from object_search.data.labels import assign_classes, load_label_rules

MAPPING = (
    "raw_class_label,class_label,off_pool,needs_review,basis\n"
    "mug,tableware_mug,False,False,name_normalization\n"
    "bat,sports_bat,True,False,kept_off_pool\n"
)
OVERRIDES = (
    "image_path,raw_class_label,class_label,off_pool,needs_review,note\n"
    "images/t_footwear_1.jpg,footwear,footwear_sandals,False,False,checked\n"
    "images/t_footwear_2.jpg,footwear,footwear_slippers,False,True,checked\n"
)
EXCLUDED = "image_path,reason\nimages/t_mug_9.jpg,not a mug\n"


def write_reference(directory: Path, overrides: str = OVERRIDES) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "class_mapping.csv").write_text(MAPPING)
    (directory / "image_class_overrides.csv").write_text(overrides)
    (directory / "excluded_images.csv").write_text(EXCLUDED)
    return directory


def table(*rows: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["image_path", "raw_class_label"])


def test_maps_fixed_labels_per_photo_overrides_and_excluded_flags(tmp_path: Path) -> None:
    rules = load_label_rules(write_reference(tmp_path))

    out = assign_classes(
        table(
            ("images/t_mug_1.jpg", "mug"),
            ("images/t_bat_1.jpg", "bat"),
            ("images/t_footwear_1.jpg", "footwear"),
            ("images/t_footwear_2.jpg", "footwear"),
            ("images/t_mug_9.jpg", "mug"),
        ),
        rules,
    )

    assert list(out["class_label"]) == [
        "tableware_mug",
        "sports_bat",
        "footwear_sandals",
        "footwear_slippers",
        "tableware_mug",
    ]
    assert list(out["off_pool"]) == [False, True, False, False, False]
    assert list(out["needs_review"]) == [False, False, False, True, True]


def test_rejects_an_unmapped_raw_label(tmp_path: Path) -> None:
    rules = load_label_rules(write_reference(tmp_path))

    with pytest.raises(DataContractError, match="'kettle'"):
        assign_classes(table(("images/t_kettle_1.jpg", "kettle")), rules)


def test_rejects_a_split_label_photo_without_an_override(tmp_path: Path) -> None:
    rules = load_label_rules(write_reference(tmp_path))

    with pytest.raises(DataContractError, match="per-photo class"):
        assign_classes(table(("images/t_footwear_3.jpg", "footwear")), rules)


def test_rejects_an_override_written_for_another_raw_label(tmp_path: Path) -> None:
    # the override for photo 2 says raw label "shoes", but the photo's row says "footwear"
    overrides = OVERRIDES.replace("t_footwear_2.jpg,footwear", "t_footwear_2.jpg,shoes")
    rules = load_label_rules(write_reference(tmp_path, overrides))

    with pytest.raises(DataContractError, match="written for raw label 'shoes'"):
        assign_classes(table(("images/t_footwear_2.jpg", "footwear")), rules)


def test_rejects_reference_rows_for_photos_not_in_the_table(tmp_path: Path) -> None:
    rules = load_label_rules(write_reference(tmp_path))
    rows = table(("images/t_footwear_1.jpg", "footwear"), ("images/t_footwear_2.jpg", "footwear"))

    with pytest.raises(DataContractError, match="t_mug_9.jpg"):  # excluded photo is missing
        assign_classes(rows, rules)


def test_rejects_repeated_keys_in_a_reference_table(tmp_path: Path) -> None:
    reference = write_reference(tmp_path)
    (reference / "class_mapping.csv").write_text(MAPPING + "mug,tableware_cup,False,False,x\n")

    with pytest.raises(DataContractError, match="more than once"):
        load_label_rules(reference)


def test_rejects_a_raw_label_in_both_tables(tmp_path: Path) -> None:
    reference = write_reference(tmp_path)
    (reference / "class_mapping.csv").write_text(MAPPING + "footwear,footwear_x,False,False,x\n")

    with pytest.raises(DataContractError, match="both reference tables"):
        load_label_rules(reference)
