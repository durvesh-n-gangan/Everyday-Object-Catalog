"""Tests for reading the raw sheet, duplicate handling and table contracts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from helpers import write_files
from object_search.data.contracts import DataContractError, check_clean_table
from object_search.data.dedupe import (
    QuarantineEntry,
    apply_quarantine,
    drop_removed_rows,
    plan_quarantine,
    read_quarantine_log,
    write_quarantine_log,
)
from object_search.data.ingest import normalize, read_raw
from object_search.domain.invariants import identity_conflicts
from object_search.domain.records import COLUMNS


def test_normalize_fixes_backslashes_and_folds_the_stray_id_column() -> None:
    raw = pd.DataFrame(
        {
            "image_path": ["images\\team14_watch (1).jpg ", "images/a.jpg"],
            "class_label": [" watch ", "mug"],
            "instance_id": [None, "ID2"],
            "Unnamed: 5": ["ID1", "ignored"],
        }
    )

    out = normalize(raw)

    assert list(out["image_path"]) == ["images/team14_watch (1).jpg", "images/a.jpg"]
    assert list(out["instance_id"]) == ["ID1", "ID2"]
    assert list(out["raw_class_label"]) == ["watch", "mug"]
    assert "Unnamed: 5" not in out.columns


def test_normalize_rejects_paths_outside_images() -> None:
    raw = pd.DataFrame(
        {"image_path": ["../secret.jpg"], "class_label": ["x"], "instance_id": [None]}
    )

    with pytest.raises(DataContractError, match="not plain files under images/"):
        normalize(raw)


def test_read_raw_names_missing_columns(tmp_path: Path) -> None:
    pd.DataFrame({"image_path": ["images/a.jpg"]}).to_excel(tmp_path / "x.xlsx", index=False)

    with pytest.raises(DataContractError, match="class_label"):
        read_raw(tmp_path / "x.xlsx")


def test_plan_keeps_a_referenced_copy_and_moves_the_rest(tmp_path: Path) -> None:
    images = tmp_path / "images"
    write_files(images, {"a.jpg": b"same", "b.jpg": b"same", "c.jpg": b"same", "d.jpg": b"other"})

    plan = plan_quarantine(images, referenced={"b.jpg", "c.jpg"})

    assert plan == [
        QuarantineEntry("a.jpg", "b.jpg", False),
        QuarantineEntry("c.jpg", "b.jpg", True),
    ]
    moved = apply_quarantine(plan, images, tmp_path / "quarantine")
    assert moved == plan
    assert sorted(p.name for p in images.iterdir()) == ["b.jpg", "d.jpg"]


def test_apply_quarantine_refuses_to_overwrite(tmp_path: Path) -> None:
    write_files(tmp_path, {"images/a.jpg": b"x", "quarantine/a.jpg": b"old"})

    with pytest.raises(DataContractError, match="already exists"):
        apply_quarantine(
            [QuarantineEntry("a.jpg", "b.jpg", False)], tmp_path / "images", tmp_path / "quarantine"
        )


def test_quarantine_log_round_trips_without_repeats(tmp_path: Path) -> None:
    log = tmp_path / "log.csv"
    entry = QuarantineEntry("a.jpg", "b.jpg", True)

    write_quarantine_log(log, [entry, entry])

    assert read_quarantine_log(log) == [entry]
    assert read_quarantine_log(tmp_path / "absent.csv") == []


def test_drop_removed_rows_accepts_only_quarantined_gaps(tmp_path: Path) -> None:
    write_files(tmp_path, {"images/a.jpg": b"a"})
    table = pd.DataFrame({"image_path": ["images/a.jpg", "images/gone.jpg"]})

    kept, dropped = drop_removed_rows(table, tmp_path, quarantined={"gone.jpg"})

    assert list(kept["image_path"]) == ["images/a.jpg"]
    assert dropped == ("images/gone.jpg",)
    with pytest.raises(DataContractError, match="never quarantined"):
        drop_removed_rows(table, tmp_path, quarantined=set())


def valid_table() -> pd.DataFrame:
    row = {
        "image_path": "images/team3_mug_1.jpg",
        "class_label": "tableware_mug",
        "attributes": "color:red;material:unknown;condition:unknown;size:unknown",
        "caption": "red mug",
        "split": "train",
        "instance_id": "Team3_tableware_mug_01",
        "extra_attributes": "",
        "off_pool": False,
        "needs_review": False,
        "caption_source": "original",
        "instance_id_source": "derived_block5",
        "original_image_id": None,
        "raw_class_label": "mug",
    }
    second = {**row, "image_path": "images/team3_mug_2.jpg"}
    return pd.DataFrame([row, second], columns=list(COLUMNS))


def test_contract_accepts_a_valid_table() -> None:
    check_clean_table(valid_table(), ("train", "val"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.drop(columns=["caption"]), "columns must be"),
        (lambda t: t.assign(image_path=["images/a.jpg", "images/a.jpg"]), "more than one row"),
        (lambda t: t.assign(caption=["x", None]), "'caption' has empty cells"),
        (lambda t: t.assign(split=["train", "test"]), "unexpected split"),
        (lambda t: t.assign(split=["train", "val"]), "more than one split"),
        (lambda t: t.assign(class_label=["a", "b"]), "more than one class"),
    ],
)
def test_contract_rejects_broken_tables(change, message: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(DataContractError, match=message):
        check_clean_table(change(valid_table()), ("train", "val"))


def test_identity_conflicts_lists_objects_with_two_values() -> None:
    pairs = [("a", "train"), ("a", "val"), ("b", "train"), ("b", "train")]

    assert identity_conflicts(pairs) == {"a": ("train", "val")}
