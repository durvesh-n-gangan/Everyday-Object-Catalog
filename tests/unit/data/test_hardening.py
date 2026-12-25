"""Regression tests for the S2-S5 code review findings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from helpers import write_files, write_mini_dataset
from object_search.cli import main
from object_search.data.contracts import DataContractError
from object_search.data.dedupe import QuarantineEntry, apply_quarantine
from object_search.data.review import apply_instance_overrides, review_status, write_review_sheets
from review_fixtures import THREE_MUGS, jpeg, overrides_for, v1_table


def test_gate_requires_three_verified_team16_objects_in_each_team16_class() -> None:
    two_objects = {n: ("a", "b")[n % 2] for n in range(1, 16)}

    status = review_status(v1_table(), overrides_for(v1_table(), two_objects))

    assert not status.gate_met
    assert any("verified Team16 objects" in problem for problem in status.problems)


def test_a_photo_flagged_for_review_keeps_its_object_unverified() -> None:
    table = v1_table()
    table.loc[0, "needs_review"] = True  # photo 1 belongs to the blue-diamond mug

    regrouped, verified = apply_instance_overrides(table, overrides_for(table, THREE_MUGS))

    ids = regrouped["instance_id"]
    assert ids[0] not in verified
    assert set(ids[ids != ids[0]]) == verified


def test_review_sheets_refuse_to_overwrite_a_filled_template(tmp_path: Path) -> None:
    write_files(tmp_path, {f"images/Team16_mug{n}.jpg": jpeg(n) for n in range(1, 16)})
    out = tmp_path / "out"
    write_review_sheets(v1_table(), tmp_path, "16", out)

    with pytest.raises(DataContractError, match="already exists"):
        write_review_sheets(v1_table(), tmp_path, "16", out)
    assert write_review_sheets(v1_table(), tmp_path, "16", out, force=True)


def test_quarantine_checks_every_target_before_moving_anything(tmp_path: Path) -> None:
    write_files(tmp_path, {"images/a.jpg": b"a", "images/b.jpg": b"b", "q/b.jpg": b"old"})
    plan = [QuarantineEntry("a.jpg", "k.jpg", False), QuarantineEntry("b.jpg", "k.jpg", False)]

    with pytest.raises(DataContractError, match="already exists"):
        apply_quarantine(plan, tmp_path / "images", tmp_path / "q")
    assert (tmp_path / "images" / "a.jpg").is_file()  # nothing was moved


def test_quarantine_reports_each_move_as_it_happens(tmp_path: Path) -> None:
    write_files(tmp_path, {"images/a.jpg": b"a", "images/b.jpg": b"b"})
    seen: list[str] = []
    plan = [QuarantineEntry("a.jpg", "k.jpg", False), QuarantineEntry("b.jpg", "k.jpg", False)]

    apply_quarantine(
        plan, tmp_path / "images", tmp_path / "q", on_moved=lambda e: seen.append(e.removed)
    )

    assert seen == ["a.jpg", "b.jpg"]


def mini_repo(tmp_path: Path) -> Path:
    rows = [
        {"image_path": f"images/Team16_mug{n}.jpg", "class_label": "mug",
         "attributes": "color:blue", "caption": "a blue mug on a table", "instance_id": None}
        for n in range(1, 16)
    ]  # fmt: skip
    images = {f"images/Team16_mug{n}.jpg": jpeg(n) for n in range(1, 16)}
    mapping = "mug,tableware_mug,False,False,name_normalization\n"
    return write_mini_dataset(tmp_path, rows, images, reference={"class_mapping.csv": mapping})


def test_clean_rejects_quarantine_combined_with_v2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = mini_repo(tmp_path)

    assert main(["clean", "--root", str(root), "--quarantine", "--version", "v2"]) == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_v2_never_writes_into_the_frozen_v1_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = mini_repo(tmp_path)
    overrides_for(v1_table(), THREE_MUGS).to_csv(
        root / "data/reference/instance_overrides.csv", index=False
    )

    code = main(
        ["clean", "--root", str(root), "--version", "v2", "--write",
         "--output", str(root / "data/processed/v1")]
    )  # fmt: skip

    assert code == 2
    assert "frozen v1" in capsys.readouterr().err


def test_a_corrupt_spreadsheet_fails_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = mini_repo(tmp_path)
    (root / "Dataset.xlsx").write_bytes(b"not a spreadsheet")

    assert main(["clean", "--root", str(root)]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_review_cli_keeps_a_filled_template_unless_forced(tmp_path: Path) -> None:
    root = mini_repo(tmp_path)

    assert main(["review", "sheets", "--team", "16", "--root", str(root)]) == 0
    assert main(["review", "sheets", "--team", "16", "--root", str(root)]) == 2
    assert main(["review", "sheets", "--team", "16", "--root", str(root), "--force"]) == 0
    assert len(pd.read_csv(root / "artifacts/review/team16/team16_review.csv")) == 15
