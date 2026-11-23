"""Tests for `objsearch data manifest` and `objsearch data verify`."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from helpers import MakeGitRepo
from object_search.cli import main

FILES = {
    "images/team14_wrist_watch (1).jpg": b"watch",
    "images/Team1_phone_charger_A_1_301.JPG": b"charger",
    "Dataset.xlsx": b"sheet",
}


def build(root: Path) -> Path:
    manifest = root / "data" / "MANIFEST.md5"
    code = main(["data", "manifest", "--root", str(root), "--output", str(manifest)])
    assert code == 0
    return manifest


def test_manifest_then_verify_succeeds(
    make_git_repo: MakeGitRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_git_repo(FILES)
    manifest = build(root)

    code = main(["data", "verify", "--root", str(root), "--manifest", str(manifest)])

    assert code == 0
    assert len(manifest.read_text().splitlines()) == 3
    assert "3 files OK" in capsys.readouterr().out


def test_verify_defaults_to_the_manifest_under_root(make_git_repo: MakeGitRepo) -> None:
    root = make_git_repo(FILES)
    build(root)

    assert main(["data", "verify", "--root", str(root)]) == 0


def test_verify_fails_and_names_each_bad_file(
    make_git_repo: MakeGitRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_git_repo(FILES)
    build(root)
    (root / "Dataset.xlsx").write_bytes(b"edited")
    (root / "images/team14_wrist_watch (1).jpg").unlink()

    code = main(["data", "verify", "--root", str(root)])

    assert code == 1
    err = capsys.readouterr().err
    assert "MISMATCH  Dataset.xlsx" in err
    assert "MISSING   images/team14_wrist_watch (1).jpg" in err


def test_verify_rejects_an_unsafe_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "MANIFEST.md5"
    manifest.write_text(f"{hashlib.md5(b'').hexdigest()}  ../outside.jpg\n")

    code = main(["data", "verify", "--root", str(tmp_path), "--manifest", str(manifest)])

    assert code == 2
    assert "unsafe path" in capsys.readouterr().err


def test_verify_reports_a_missing_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["data", "verify", "--root", str(tmp_path)]) == 2
    assert "no manifest" in capsys.readouterr().err


def test_manifest_fails_when_nothing_is_tracked(
    make_git_repo: MakeGitRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_git_repo(FILES)

    code = main(["data", "manifest", "--root", str(root), "no-such-folder"])

    assert code == 2
    assert "no tracked files" in capsys.readouterr().err


def test_manifest_reports_a_tracked_file_deleted_from_disk(
    make_git_repo: MakeGitRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_git_repo(FILES)
    (root / "Dataset.xlsx").unlink()  # still in git's index, gone from disk

    code = main(["data", "manifest", "--root", str(root)])

    assert code == 2
    assert "Dataset.xlsx" in capsys.readouterr().err


def test_verify_reports_an_unreadable_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "MANIFEST.md5"
    manifest.write_bytes(b"\xff\xfe not utf-8\n")

    code = main(["data", "verify", "--root", str(tmp_path), "--manifest", str(manifest)])

    assert code == 2
    assert "error:" in capsys.readouterr().err
