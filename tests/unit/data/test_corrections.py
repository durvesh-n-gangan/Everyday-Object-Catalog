"""Tests for the label corrections that apply from v2 on."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from helpers import write_mini_dataset
from object_search.cli import main
from object_search.data.attributes import attribute_vocabulary
from object_search.data.clean_cli import describe_split_change
from object_search.data.contracts import DataContractError, check_clean_table
from object_search.data.corrections import (
    ATTRIBUTE_COLUMNS,
    CAPTION_COLUMNS,
    CLASS_NAME_COLUMNS,
    CORRECTION_COLUMNS,
    LEAVE_OUT,
    VALUE_NAME_COLUMNS,
    apply_attributes,
    apply_captions,
    apply_corrections,
    load_attributes,
    load_captions,
    load_class_names,
    load_corrections,
    load_value_names,
    merge_values,
    rename_classes,
)
from object_search.data.label_space import load_table, parse_attributes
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


def test_a_new_caption_replaces_only_that_photos_caption(tmp_path: Path) -> None:
    table = flagged_table()
    path = tmp_path / "v2_captions.csv"
    pd.testing.assert_frame_equal(apply_captions(table, load_captions(path)), table)  # no file
    path.write_text(f"image_path,caption\n{PHOTO},a tall red jug with a lid\n")

    out = apply_captions(table, load_captions(path))

    assert row(out)["caption"] == "a tall red jug with a lid"
    assert row(out)["caption_source"] == "corrected"
    check_clean_table(out, ("train", "val"))
    same = [column for column in table if column not in ("caption", "caption_source")]
    pd.testing.assert_frame_equal(out[same], table[same])
    others = table["image_path"] != PHOTO
    pd.testing.assert_frame_equal(out[others], table[others])


def test_captions_must_be_short_sentences_for_known_photos(tmp_path: Path) -> None:
    path = tmp_path / "v2_captions.csv"
    path.write_text(f"image_path,caption\n{PHOTO},a jug\n")
    with pytest.raises(DataContractError, match="5-12 words"):
        load_captions(path)
    unknown = pd.DataFrame([("images/no.png", "x")], columns=list(CAPTION_COLUMNS))
    with pytest.raises(DataContractError, match="not in the table"):
        apply_captions(training_table(), unknown)


def test_renaming_a_class_changes_its_label_and_object_ids_only(tmp_path: Path) -> None:
    table = flagged_table()
    path = tmp_path / "v2_class_names.csv"
    pd.testing.assert_frame_equal(rename_classes(table, load_class_names(path)), table)  # no file
    path.write_text("class_label,new_label\nkitchen_jug,kitchen_pitcher\n")

    out = rename_classes(table, load_class_names(path))

    jugs = table["class_label"] == "kitchen_jug"
    assert set(out.loc[jugs, "class_label"]) == {"kitchen_pitcher"}
    assert not out["instance_id"].str.contains("kitchen_jug").any()
    assert out["instance_id"].nunique() == table["instance_id"].nunique()
    check_clean_table(out, ("train", "val"))
    same = [column for column in table if column not in ("class_label", "instance_id")]
    pd.testing.assert_frame_equal(out[same], table[same])
    pd.testing.assert_frame_equal(out[~jugs], table[~jugs])


def class_names(old: str, new: str) -> pd.DataFrame:
    return pd.DataFrame([(old, new)], columns=list(CLASS_NAME_COLUMNS))


def test_merging_a_class_into_another_keeps_every_object_apart() -> None:
    table = training_table()  # both classes have the object numbers 01, 02, ...

    out = rename_classes(table, class_names("kitchen_jug", "tableware_mug"))

    assert set(out["class_label"]) == set(table["class_label"]) - {"kitchen_jug"}
    assert not out["instance_id"].str.contains("kitchen_jug").any()
    pairs = set(zip(table["instance_id"], out["instance_id"], strict=True))
    assert len(pairs) == table["instance_id"].nunique() == out["instance_id"].nunique()
    others = table["class_label"] != "kitchen_jug"
    pd.testing.assert_frame_equal(out[others], table[others])
    check_clean_table(out, ("train", "val"))


def test_renaming_needs_a_known_class() -> None:
    with pytest.raises(DataContractError, match="not in the table"):
        rename_classes(training_table(), class_names("no_such", "new"))


def test_new_attributes_replace_only_the_filled_cells(tmp_path: Path) -> None:
    table = flagged_table()
    path = tmp_path / "v2_attributes.csv"
    pd.testing.assert_frame_equal(apply_attributes(table, load_attributes(path)), table)  # no file
    before = parse_attributes(row(table)["attributes"])
    color = next(
        value
        for value in attribute_vocabulary(table["attributes"])["color"]
        if value not in (before["color"], "unknown")
    )
    path.write_text(f"image_path,color,material,condition,size\n{PHOTO},{color},,,\n")

    out = apply_attributes(table, load_attributes(path))

    assert parse_attributes(row(out)["attributes"]) == {**before, "color": color}
    check_clean_table(out, ("train", "val"))
    same = [column for column in table if column != "attributes"]
    pd.testing.assert_frame_equal(out[same], table[same])
    others = table["image_path"] != PHOTO
    pd.testing.assert_frame_equal(out[others], table[others])


def test_words_for_the_same_value_become_one(tmp_path: Path) -> None:
    table = training_table()
    path = tmp_path / "v2_value_names.csv"
    pd.testing.assert_frame_equal(merge_values(table, load_value_names(path)), table)  # no file
    before = [parse_attributes(text) for text in table["attributes"]]
    old = next(values["color"] for values in before if values["color"] != "unknown")
    path.write_text(f"attribute,value,new_value\ncolor,{old},teal\n")

    out = merge_values(table, load_value_names(path))

    after = [parse_attributes(text) for text in out["attributes"]]
    assert after == [
        {**values, "color": "teal"} if values["color"] == old else values for values in before
    ]
    check_clean_table(out, ("train", "val"))
    assert old in {parse_attributes(text)["color"] for text in table["attributes"]}  # untouched


def test_merged_values_need_a_known_attribute_and_value(tmp_path: Path) -> None:
    path = tmp_path / "v2_value_names.csv"
    path.write_text("attribute,value,new_value\nshine,dull,matte\n")
    with pytest.raises(DataContractError, match="no such attribute"):
        load_value_names(path)
    path.write_text("attribute,value,new_value\ncolor,dull,matte\ncolor,dull,black\n")
    with pytest.raises(DataContractError):  # the same word twice
        load_value_names(path)
    names = pd.DataFrame([("color", "sparkly", "red")], columns=list(VALUE_NAME_COLUMNS))
    with pytest.raises(DataContractError, match="merged values not in the table"):
        merge_values(training_table(), names)


@pytest.mark.parametrize(
    ("listed", "message"),
    [
        ((PHOTO, "sparkly", "", "", ""), "color values not in the table"),
        ((PHOTO, "", "plastik", "", ""), "material values not in the table"),
        ((PHOTO, "", "", "newish", ""), "condition values not in the table"),
        ((PHOTO, "", "", "", "smallish"), "size values not in the table"),
        (("images/no.png", "", "", "", ""), "photos not in the table"),
    ],
)
def test_attributes_must_use_known_photos_and_values(listed: tuple[str, ...], message: str) -> None:
    with pytest.raises(DataContractError, match=message):
        apply_attributes(training_table(), pd.DataFrame([listed], columns=list(ATTRIBUTE_COLUMNS)))


@pytest.mark.data
def test_real_corrections_settle_all_excluded_photos(repo_root: Path) -> None:
    v1 = clean_v1(repo_root).table

    v2 = corrected_table(repo_root, v1)

    listed = load_corrections(repo_root / "data/reference/v2_corrections.csv")
    listed = listed.set_index("image_path")["class_label"]
    left_out = set(listed.index[listed == LEAVE_OUT])
    relabeled = listed[listed != LEAVE_OUT]
    excluded = pd.read_csv(repo_root / "data/reference/excluded_images.csv")["image_path"]
    assert set(excluded) <= set(listed.index)
    now = v2.set_index("image_path")
    assert not now.loc[relabeled.index, "needs_review"].any()
    assert now.loc[relabeled.index, "class_label"].to_dict() == relabeled.to_dict()
    check_clean_table(v2, ("train", "val"))
    assert {f"images/Team16_plate{n}.jpg" for n in (51, 52, 56)} <= left_out  # bowls
    assert set(v1["image_path"]) - set(v2["image_path"]) == left_out
    assert set(v2["image_path"]) <= set(v1["image_path"])
    names = load_class_names(repo_root / "data/reference/v2_class_names.csv")
    renamed = dict(zip(names["class_label"], names["new_label"], strict=True))
    assert not set(renamed) & set(v2["class_label"])
    before = v1.set_index("image_path").loc[now.index, "class_label"].replace(renamed)
    assert set(now.index[before != now["class_label"]]) <= set(relabeled.index)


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
    (reference / "v2_captions.csv").write_text(
        f"image_path,caption\n{mugs[0]},a tall blue mug by a window\n"
        f"{wrong},a blue pen lying on a desk\n"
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
    # a corrected caption wins over the one rebuilt from the attributes
    assert row(load_table(root, "v2"), wrong)["caption"] == "a blue pen lying on a desk"
    assert row(v1, mugs[0])["caption"] == "a blue mug on a table"
    assert row(load_table(root, "v2"), mugs[0])["caption"] == "a tall blue mug by a window"
    sheets = {path.name for path in (root / "artifacts/review/team3").iterdir()}
    assert sheets == {"team3_stationery_pen.png", "team3_review.csv"}
