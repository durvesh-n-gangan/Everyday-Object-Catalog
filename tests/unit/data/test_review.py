"""Tests for the object review: contact sheets, overrides, the S6 gate and the v2 split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from helpers import write_files, write_mini_dataset
from object_search.cli import main
from object_search.data.contracts import DataContractError
from object_search.data.review import (
    apply_instance_overrides,
    contact_sheet,
    import_review_template,
    load_instance_overrides,
    review_status,
    write_review_sheets,
)
from object_search.data.split import SplitError, split_v2
from review_fixtures import THREE_MUGS, jpeg, overrides_for, v1_table

HEADER = "image_path,object,reviewer,reviewed_on,note\n"


def test_contact_sheet_lays_out_ten_per_row(tmp_path: Path) -> None:
    photos = []
    for n in range(12):
        path = tmp_path / f"{n}.jpg"
        path.write_bytes(jpeg(n * 10))
        photos.append((path, str(n)))

    sheet = contact_sheet(photos, "title")

    assert sheet.size == (10 * 100 + 4, 22 + 2 * 114 + 4)


def test_review_sheets_write_a_png_per_class_and_a_template(tmp_path: Path) -> None:
    table = v1_table()
    for n in range(1, 16):
        (tmp_path / "images").mkdir(exist_ok=True)
        (tmp_path / f"images/Team16_mug{n}.jpg").write_bytes(jpeg(n))

    written = write_review_sheets(table, tmp_path, "16", tmp_path / "out")

    assert [p.name for p in written] == ["team16_tableware_mug.png", "team16_review.csv"]
    template = pd.read_csv(written[1], keep_default_na=False)
    assert list(template.columns) == [
        "image_path", "current_instance_id", "object", "reviewer", "reviewed_on", "note"
    ]  # fmt: skip
    assert len(template) == 15
    with pytest.raises(DataContractError, match="no photos from team 99"):
        write_review_sheets(table, tmp_path, "99", tmp_path / "out")


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("images/a.jpg,Blue Mug,Durvesh,2026-11-23,", "short lowercase name"),
        ("images/a.jpg,blue,,2026-11-23,", "reviewer is empty"),
        ("images/a.jpg,blue,Durvesh,23/11/2026,", "YYYY-MM-DD"),
    ],
)
def test_overrides_are_validated(tmp_path: Path, line: str, message: str) -> None:
    path = tmp_path / "o.csv"
    path.write_text(HEADER + line + "\n")

    with pytest.raises(DataContractError, match=message):
        load_instance_overrides(path)


def test_overrides_reject_repeated_photos_and_wrong_columns(tmp_path: Path) -> None:
    path = tmp_path / "o.csv"
    path.write_text(HEADER + "images/a.jpg,a,D,2026-11-23,\n" * 2)
    with pytest.raises(DataContractError, match="listed twice"):
        load_instance_overrides(path)
    path.write_text("image_path,object\n")
    with pytest.raises(DataContractError, match="columns must be"):
        load_instance_overrides(path)
    assert load_instance_overrides(tmp_path / "absent.csv").empty


def test_overrides_regroup_photos_and_only_fully_reviewed_objects_are_verified() -> None:
    table = v1_table()
    partial = overrides_for(table, {n: THREE_MUGS[n] for n in range(1, 13)})

    regrouped, verified = apply_instance_overrides(table, partial)

    assert verified == {
        "Team16_tableware_mug_obj-blue-diamond",
        "Team16_tableware_mug_obj-steel",
        "Team16_tableware_mug_obj-yellow",
    }
    assert "Team16_tableware_mug_03" in set(regrouped["instance_id"])  # photos 13-15, unreviewed
    with pytest.raises(DataContractError, match="not in the table"):
        apply_instance_overrides(table, overrides_for(table, {99: "x"}))


def test_gate_needs_every_team16_photo_reviewed() -> None:
    table = v1_table()

    partial = review_status(table, overrides_for(table, {1: "a"}))
    full = review_status(table, overrides_for(table, THREE_MUGS))

    assert not partial.gate_met
    assert any("Team16 photos reviewed: 6.7%" in p for p in partial.problems)
    assert full.gate_met


def test_a_filled_template_imports_into_the_overrides(tmp_path: Path) -> None:
    write_files(tmp_path, {f"images/Team16_mug{n}.jpg": jpeg(n) for n in range(1, 16)})
    template = write_review_sheets(v1_table(), tmp_path, "16", tmp_path / "out")[-1]
    filled = pd.read_csv(template, dtype=str, keep_default_na=False)
    filled.loc[:4, ["object", "reviewer", "reviewed_on"]] = [
        "blue-diamond",
        "Durvesh",
        "2026-11-23",
    ]
    filled.to_csv(template, index=False)  # rows 6-15 left blank: not reviewed yet
    overrides = tmp_path / "instance_overrides.csv"

    count = import_review_template(template, overrides)

    loaded = load_instance_overrides(overrides)
    assert count == 5
    assert list(loaded.columns) == ["image_path", "object", "reviewer", "reviewed_on", "note"]
    assert set(loaded["object"]) == {"blue-diamond"}

    filled.loc[0, "object"] = "steel"  # a second import replaces earlier rows for the same photo
    filled.to_csv(template, index=False)
    assert import_review_template(template, overrides) == 5
    assert (
        load_instance_overrides(overrides)
        .set_index("image_path")
        .loc["images/Team16_mug1.jpg", "object"]
        == "steel"
    )


def test_importing_a_half_filled_row_is_refused(tmp_path: Path) -> None:
    template = tmp_path / "t.csv"
    template.write_text(
        "image_path,current_instance_id,object,reviewer,reviewed_on,note\n"
        "images/Team16_mug1.jpg,Team16_tableware_mug_01,blue-diamond,,2026-11-23,\n"
    )

    with pytest.raises(DataContractError, match="reviewer is empty"):
        import_review_template(template, tmp_path / "o.csv")
    assert not (tmp_path / "o.csv").exists()


def test_split_v2_refuses_without_verified_objects() -> None:
    with pytest.raises(SplitError, match="no verified objects"):
        split_v2(v1_table(), frozenset())


def test_split_v2_puts_verified_team16_objects_in_test_val_and_train() -> None:
    regrouped, verified = apply_instance_overrides(
        v1_table(), overrides_for(v1_table(), THREE_MUGS)
    )

    split = split_v2(regrouped, verified)

    sides = split.groupby(regrouped["instance_id"]).agg(set)
    assert all(len(s) == 1 for s in sides)
    assert sorted(next(iter(s)) for s in sides) == ["test", "train", "val"]


def test_split_v2_needs_three_verified_team16_objects_per_class() -> None:
    two_mugs = {n: ("a", "b")[n % 2] for n in range(1, 16)}
    regrouped, verified = apply_instance_overrides(v1_table(), overrides_for(v1_table(), two_mugs))

    with pytest.raises(SplitError, match="needs 3"):
        split_v2(regrouped, verified)


def test_split_v2_gives_small_classes_a_test_and_a_val_object() -> None:
    # three 5-photo objects: a 15% target (2.25 photos) alone would never take a whole object
    table = v1_table(team="3", photos=15)
    reviewed = pd.DataFrame(
        [
            (f"images/Team3_mug{n}.jpg", f"m{(n - 1) // 5}", "Durvesh", "2026-11-23", "")
            for n in range(1, 16)
        ],
        columns=["image_path", "object", "reviewer", "reviewed_on", "note"],
    )
    regrouped, verified = apply_instance_overrides(table, reviewed)

    split = split_v2(regrouped, verified)

    assert sorted(split.groupby(regrouped["instance_id"]).first()) == ["test", "train", "val"]


def test_split_v2_keeps_unverified_objects_in_train() -> None:
    other = v1_table(team="3", photos=10)
    table = pd.concat([v1_table(), other], ignore_index=True)
    regrouped, verified = apply_instance_overrides(table, overrides_for(table, THREE_MUGS))

    split = split_v2(regrouped, verified)

    assert set(split[regrouped["image_path"].str.contains("Team3_")]) == {"train"}


def mini_repo(tmp_path: Path) -> Path:
    rows = [
        {"image_path": f"images/Team16_mug{n}.jpg", "class_label": "mug",
         "attributes": "color:blue", "caption": "a blue mug on a table", "instance_id": None}
        for n in range(1, 16)
    ]  # fmt: skip
    images = {f"images/Team16_mug{n}.jpg": jpeg(n) for n in range(1, 16)}
    mapping = "mug,tableware_mug,False,False,name_normalization\n"
    return write_mini_dataset(tmp_path, rows, images, reference={"class_mapping.csv": mapping})


def test_review_cli_writes_sheets_and_reports_the_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = mini_repo(tmp_path)

    assert main(["review", "sheets", "--team", "16", "--root", str(root)]) == 0
    assert (root / "artifacts/review/team16/team16_tableware_mug.png").is_file()
    assert main(["review", "status", "--root", str(root)]) == 1
    assert "S6 gate not met" in capsys.readouterr().out


def test_v2_release_is_refused_until_the_gate_is_met_then_writes_a_test_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = mini_repo(tmp_path)

    assert main(["clean", "--root", str(root), "--version", "v2", "--write"]) == 1
    assert "S6 review gate" in capsys.readouterr().err

    reviewed = overrides_for(v1_table(), THREE_MUGS)
    reviewed.to_csv(root / "data/reference/instance_overrides.csv", index=False)
    assert main(["review", "status", "--root", str(root)]) == 0
    assert main(["clean", "--root", str(root), "--version", "v2", "--write"]) == 0

    v2 = pd.read_csv(root / "data/processed/v2/clean.csv")
    assert set(v2["split"]) == {"train", "val", "test"}
    assert "photos whose split changed" in (root / "data/processed/v2/split_change.md").read_text()
