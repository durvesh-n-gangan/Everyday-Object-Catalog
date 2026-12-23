"""End-to-end tests of `objsearch clean` on a tiny dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from helpers import write_mini_dataset
from object_search.cli import main
from object_search.data.pipeline import OUTPUT_FILES

ROWS = [
    *[
        {
            "image_path": f"images/team99_mug_{n}.jpg",
            "class_label": "mug",
            "attributes": "colour:Blue;matrial:ceramic",
            "caption": "a blue ceramic mug on a desk" if n != 3 else None,
            "instance_id": f"MUG{n}",
        }
        for n in range(1, 11)
    ],
    {
        "image_path": "images\\team99_pen_1_a.jpg",
        "class_label": "pen",
        "attributes": "color:black",
        "caption": "black pen",
        "instance_id": None,
    },
    {
        "image_path": "images/team99_pen_1_b.jpg",
        "class_label": "pen",
        "attributes": "color:black",
        "caption": "black pen again",
        "instance_id": None,
    },
]
IMAGES = {
    **{f"images/team99_mug_{n}.jpg": f"mug{n}".encode() for n in range(1, 11)},
    "images/team99_pen_1_a.jpg": b"pen-a",
    "images/team99_pen_1_b.jpg": b"pen-b",
}
MAPPING = (
    "mug,tableware_mug,False,False,name_normalization\n"
    "pen,stationery_pen,False,False,name_normalization\n"
)


def mini_repo(tmp_path: Path, images: dict[str, bytes] | None = None) -> Path:
    return write_mini_dataset(
        tmp_path, ROWS, images or IMAGES, reference={"class_mapping.csv": MAPPING}
    )


def test_dry_run_reports_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = mini_repo(tmp_path)

    assert main(["clean", "--root", str(root)]) == 0

    assert "12 rows from 12" in capsys.readouterr().out
    assert not (root / "data" / "processed").exists()


def test_write_produces_a_valid_v1(tmp_path: Path) -> None:
    root = mini_repo(tmp_path)

    assert main(["clean", "--root", str(root), "--write"]) == 0

    out = root / "data" / "processed" / "v1"
    assert sorted(p.name for p in out.iterdir()) == sorted(OUTPUT_FILES)
    clean = pd.read_csv(out / "clean.csv")
    assert set(clean["split"]) == {"train", "val"}
    assert (
        clean.loc[clean["image_path"] == "images/team99_mug_3.jpg", "caption_source"].item()
        == "derived"
    )
    assert clean[clean["class_label"] == "stationery_pen"]["instance_id"].nunique() == 1
    assert "# Cleaned dataset audit (v1)" in (out / "audit.md").read_text()


def test_duplicates_block_writing_until_quarantined(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    images = {**IMAGES, "images/team99_mug_10.jpg": b"mug1"}  # same bytes as mug 1
    root = mini_repo(tmp_path, images)

    assert main(["clean", "--root", str(root), "--write"]) == 1
    assert "--quarantine first" in capsys.readouterr().err

    assert main(["clean", "--root", str(root), "--quarantine"]) == 0
    assert (root / "duplicates_removed" / "team99_mug_10.jpg").is_file()
    log = pd.read_csv(root / "data" / "reference" / "quarantined_duplicates.csv")
    assert list(log["removed"]) == ["team99_mug_10.jpg"]

    assert main(["clean", "--root", str(root), "--write"]) == 0
    clean = pd.read_csv(root / "data" / "processed" / "v1" / "clean.csv")
    assert len(clean) == 11


def test_quarantine_with_no_duplicates_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = mini_repo(tmp_path)

    assert main(["clean", "--root", str(root), "--quarantine"]) == 0
    assert "no duplicate photos" in capsys.readouterr().out


def test_an_unmapped_label_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = write_mini_dataset(tmp_path, ROWS, IMAGES)  # empty class mapping

    assert main(["clean", "--root", str(root)]) == 2
    assert "not in class_mapping.csv" in capsys.readouterr().err
