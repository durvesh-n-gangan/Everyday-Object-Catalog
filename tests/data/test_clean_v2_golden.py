"""The committed v2 dataset must be exactly what the pipeline builds from data/reference/."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from object_search.cli import main
from object_search.data.label_space import load_table, parse_attributes

FILES = ("clean.csv", "photo_ids.csv", "split_change.md")
# One object keeps one value of each attribute, except here. The first eleven are groups of two or
# more photo sets of one team, which gave each set its own word. The plate is purple in one photo,
# and one plate of a white set is broken in one photo.
MIXED = {
    ("condition", "Team15_electronics_mouse_07"),
    ("condition", "Team24_personal_care_toothbrush_01"),
    ("condition", "Team24_sports_tennis_ball_02"),
    ("condition", "Team24_sports_tennis_ball_03"),
    ("condition", "Team24_tools_screwdriver_05"),
    ("condition", "Team24_tools_screwdriver_09"),
    ("condition", "Team9_tableware_cup_07"),
    ("size", "Team13_personal_care_soap_bar_03"),
    ("size", "Team14_personal_care_toothbrush_01"),
    ("size", "Team14_personal_care_toothbrush_02"),
    ("size", "Team9_travel_umbrella_10"),
    ("color", "Team16_tableware_plate_07"),
    ("condition", "Team16_tableware_plate_13"),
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
