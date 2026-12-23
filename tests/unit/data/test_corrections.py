"""Tests for the label corrections that apply from v2 on."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from helpers import write_mini_dataset
from object_search.cli import main
from object_search.data.clean_cli import describe_split_change
from object_search.data.contracts import DataContractError, check_clean_table
from object_search.data.corrections import (
    CORRECTION_COLUMNS,
    LEAVE_OUT,
    apply_corrections,
    load_corrections,
)
from object_search.data.label_space import load_table
from object_search.data.pipeline import clean_v1, corrected_table
from review_fixtures import THREE_MUGS, jpeg, overrides_for, v1_table
from training_fixtures import training_table

PHOTO = "images/Team2_kitchen_jug_1_0.png"


def corrections(*rows: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame([(*row, "checked") for row in rows], columns=list(CORRECTION_COLUMNS))


def flagged_table() -> pd.DataFrame:
    table = training_table()
    table.loc[table["image_path"] == PHOTO, "needs_review"] = True
    return table


def row(table: pd.DataFrame, path: str = PHOTO) -> pd.Series:
    return table.set_index("image_path").loc[path]


def test_relabeling_gives_the_photo_its_own_object_and_caption() -> None:
    table = flagged_table()

    out = apply_corrections(table, corrections((PHOTO, "tableware_mug")))

    photo = row(out)
    assert photo["class_label"] == "tableware_mug"
    assert photo["instance_id"] == "Team2_tableware_mug_04"  # objects 1 to 3 are taken
    assert photo["caption"] == "red mug on a plain background"
    assert photo["caption_source"] == "derived"
    assert not photo["needs_review"]
    assert photo["raw_class_label"] == "kitchen_jug"  # what the team typed is kept
    check_clean_table(out, ("train", "val"))
    rest = out[out["image_path"] != PHOTO].set_index("image_path")
    before = table[table["image_path"] != PHOTO].set_index("image_path")
    pd.testing.assert_frame_equal(rest.sort_index(), before.sort_index())
    assert row(table)["class_label"] == "kitchen_jug"  # the input is untouched


def test_confirming_a_label_only_clears_the_review_flag() -> None:
    table = flagged_table()

    out = apply_corrections(table, corrections((PHOTO, "kitchen_jug")))

    before, after = row(table), row(out)
    assert not after["needs_review"]
    pd.testing.assert_series_equal(
        after.drop("needs_review"), before.drop("needs_review"), check_names=False
    )


def test_a_photo_can_be_left_out() -> None:
    table = training_table()

    out = apply_corrections(table, corrections((PHOTO, LEAVE_OUT)))

    kept = table[table["image_path"] != PHOTO].set_index("image_path").sort_index()
    pd.testing.assert_frame_equal(out.set_index("image_path").sort_index(), kept)
    assert PHOTO in set(table["image_path"])  # the input is untouched


def test_the_split_change_counts_left_out_photos_separately() -> None:
    table = training_table()

    change = describe_split_change(table, apply_corrections(table, corrections((PHOTO, LEAVE_OUT))))

    assert f"photos whose split changed: 0 of {len(table) - 1}\n" in change
    assert "photos left out: 1\n" in change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("images/missing.png", "tableware_mug"), "photos not in the table"),
        ((PHOTO, "tableware_mugg"), "classes not in the table"),
    ],
)
def test_rejects_unknown_photos_and_classes(change: tuple[str, str], message: str) -> None:
    with pytest.raises(DataContractError, match=message):
        apply_corrections(training_table(), corrections(change))


def test_loading_checks_the_file(tmp_path: Path) -> None:
    path = tmp_path / "v2_corrections.csv"
    assert load_corrections(path).empty  # no file, no corrections

    path.write_text("image_path,class_label,note\na,b,c\na,b,c\n")
    with pytest.raises(DataContractError, match="more than once"):
        load_corrections(path)
    path.write_text("image_path,class_label\na,b\n")
    with pytest.raises(DataContractError, match="columns"):
        load_corrections(path)


@pytest.mark.data
def test_real_corrections_settle_all_excluded_photos(repo_root: Path) -> None:
    v1 = clean_v1(repo_root).table

    v2 = corrected_table(repo_root, v1)

    excluded = pd.read_csv(repo_root / "data/reference/excluded_images.csv")["image_path"]
    settled = v2.set_index("image_path").loc[excluded]
    assert not settled["needs_review"].any()
    assert settled["class_label"].to_dict() == {
        "images/Team15_bottle_42.jpg": "tableware_water_bottle",
        "images/team14_slippers (61).jpg": "footwear_flip_flops",
        "images/team3_comb_020.jpg": "personal_care_comb",
    }
    check_clean_table(v2, ("train", "val"))
    bowls = {f"images/Team16_plate{n}.jpg" for n in (51, 52, 56)}
    assert set(v1["image_path"]) - set(v2["image_path"]) == bowls
    assert set(v2["image_path"]) <= set(v1["image_path"])
    before = v1[~v1["image_path"].isin(bowls)].set_index("image_path").sort_index()
    changed = before["class_label"] != v2.set_index("image_path").sort_index()["class_label"]
    sneakers = {f"images/team8_shoes_{n:03d}.jpg" for n in range(46, 56)}
    assert set(changed[changed].index) == {"images/team14_slippers (61).jpg", *sneakers}
    assert set(v2.set_index("image_path").loc[sorted(sneakers), "class_label"]) == {
        "footwear_sneakers"
    }


def test_a_correction_reaches_v2_and_its_review_but_not_v1(tmp_path: Path) -> None:
    mugs = [f"images/Team16_mug{n}.jpg" for n in range(1, 16)]
    wrong, pen = "images/Team3_mug1.jpg", "images/Team3_pen6.jpg"  # `wrong` shows a pen
    rows = [
        {
            "image_path": path,
            "class_label": "pen" if path == pen else "mug",
            "attributes": "color:blue",
            "caption": "a blue mug on a table",
            "instance_id": None,
        }
        for path in [*mugs, wrong, pen]
    ]
    root = write_mini_dataset(
        tmp_path,
        rows,
        {row["image_path"]: jpeg(n * 10) for n, row in enumerate(rows)},
        reference={
            "class_mapping.csv": (
                "mug,tableware_mug,False,False,x\npen,stationery_pen,False,False,x\n"
            ),
            "excluded_images.csv": f"{wrong},a pen\n",
        },
    )
    reference = root / "data/reference"
    (reference / "v2_corrections.csv").write_text(
        f"image_path,class_label,note\n{wrong},stationery_pen,a pen\n"
    )
    overrides_for(v1_table(), THREE_MUGS).to_csv(reference / "instance_overrides.csv", index=False)

    assert main(["clean", "--root", str(root), "--write"]) == 0
    assert main(["clean", "--root", str(root), "--version", "v2", "--write"]) == 0
    assert main(["review", "sheets", "--team", "3", "--root", str(root)]) == 0

    v1 = pd.read_csv(root / "data/processed/v1/clean.csv")
    assert row(v1, wrong)["class_label"] == "tableware_mug"
    assert row(v1, wrong)["needs_review"]
    assert wrong not in set(load_table(root, "v1")["image_path"])
    assert row(load_table(root, "v2"), wrong)["class_label"] == "stationery_pen"
    sheets = {path.name for path in (root / "artifacts/review/team3").iterdir()}
    assert sheets == {"team3_stationery_pen.png", "team3_review.csv"}
