"""Tests for grouping photos into physical objects."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from object_search.data.contracts import DataContractError
from object_search.data.instances import assign_instances, derive_instance, file_number, team_of

NO_COUNTS = pd.Series(dtype=int)
PATTERN = "derived_pattern_filename"


@pytest.mark.parametrize(
    ("path", "raw", "original", "expected"),
    [
        (
            "images/team23_bottle_7.jpg",
            "water_bottle_3",
            math.nan,
            ("Team23_water_bottle_3", "derived_from_class"),
        ),
        ("images/Team17_pen_3_2.jpg", "pen", math.nan, ("Team17_pen_3", PATTERN)),
        ("images/team9_cup_10_c.jpg", "cup", math.nan, ("team9_cup_10", PATTERN)),
        (
            "images/team14_watch (1).jpg",
            "watch",
            "Team14_BlackWatch_A",
            ("Team14_BlackWatch", "derived_pattern_id"),
        ),
        ("images/Team16_mug7.jpg", "mug", "MUG7", ("Team16_tableware_mug_blk2", "derived_block5")),
        ("images/team5_bag_G.jpg", "bag", math.nan, ("team5_bag_G", "derived_unique")),
    ],
)
def test_derive_instance_tries_rules_in_order(
    path: str, raw: str, original: object, expected: tuple[str, str]
) -> None:
    assert derive_instance(path, raw, "tableware_mug", original, NO_COUNTS) == expected


def test_an_id_shared_by_several_photos_wins() -> None:
    counts = pd.Series({"KEY1": 2})

    assert derive_instance("images/t_k_1.jpg", "k", "c", "KEY1", counts) == (
        "KEY1",
        "original_grouped",
    )


def test_helpers_read_team_and_file_number() -> None:
    assert team_of("images/team 14_x.jpg") == "team_14"
    assert team_of("x.jpg") == "unknown_team"
    assert file_number("images/a_012.JPG") == 12
    assert file_number("images/a.jpg") is None


def rows(*items: tuple[str, str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"image_path": p, "raw_class_label": "x", "class_label": c, "instance_id": i}
            for p, c, i in items
        ]
    )


def test_assign_instances_numbers_objects_per_team_and_class_in_file_order() -> None:
    table = rows(
        ("images/Team16_mug6.jpg", "tableware_mug", "M6"),
        ("images/Team16_mug1.jpg", "tableware_mug", "M1"),
        ("images/Team16_mug2.jpg", "tableware_mug", "M2"),
    )

    out = assign_instances(table)

    assert list(out["instance_id"]) == [
        "Team16_tableware_mug_02",
        "Team16_tableware_mug_01",
        "Team16_tableware_mug_01",
    ]
    assert list(out["original_image_id"]) == ["M6", "M1", "M2"]
    assert set(out["instance_id_source"]) == {"derived_block5"}


def test_an_id_shared_across_classes_is_split_by_class() -> None:
    table = rows(
        ("images/team3_a_1.jpg", "tableware_mug", "SAME"),
        ("images/team3_b_1.jpg", "tableware_cup", "SAME"),
    )

    out = assign_instances(table)

    assert out["instance_id"].nunique() == 2


def test_an_id_shared_across_teams_is_rejected() -> None:
    table = rows(
        ("images/team3_a_1.jpg", "tableware_mug", "SAME"),
        ("images/team4_a_1.jpg", "tableware_mug", "SAME"),
    )

    with pytest.raises(DataContractError, match="span two teams"):
        assign_instances(table)
