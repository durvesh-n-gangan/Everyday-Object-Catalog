"""Tests for building and verifying the MD5 data manifest."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from helpers import MakeGitRepo, write_files
from object_search.data.manifest import (
    ManifestEntry,
    ManifestError,
    build_manifest,
    compute_md5,
    format_manifest,
    parse_manifest,
    tracked_files,
    verify_manifest,
)

# Real-world names from this dataset: a space and parentheses, and an uppercase extension.
FILES = {
    "images/team14_wrist_watch (1).jpg": b"watch",
    "images/Team1_phone_charger_A_1_301.JPG": b"charger",
    "Dataset.xlsx": b"sheet",
}
EMPTY_MD5 = hashlib.md5(b"").hexdigest()


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def test_compute_md5_matches_hashlib_on_a_multi_chunk_file(tmp_path: Path) -> None:
    path = tmp_path / "big.bin"
    data = b"x" * 3_000_000
    path.write_bytes(data)

    assert compute_md5(path) == md5(data)


def test_round_trip_keeps_spaces_parentheses_and_case(tmp_path: Path) -> None:
    write_files(tmp_path, FILES)

    entries = build_manifest(tmp_path, FILES)
    report = verify_manifest(tmp_path, parse_manifest(format_manifest(entries)))

    assert {entry.path for entry in entries} == set(FILES)
    assert report.ok
    assert report.checked == 3


def test_format_is_md5sum_compatible_and_sorted(tmp_path: Path) -> None:
    write_files(tmp_path, {"b.jpg": b"b", "a b.jpg": b"a"})

    text = format_manifest(build_manifest(tmp_path, ["b.jpg", "a b.jpg"]))

    assert text == f"{md5(b'a')}  a b.jpg\n{md5(b'b')}  b.jpg\n"


def test_detects_a_corrupted_file(tmp_path: Path) -> None:
    write_files(tmp_path, FILES)
    entries = build_manifest(tmp_path, FILES)
    (tmp_path / "Dataset.xlsx").write_bytes(b"edited")

    report = verify_manifest(tmp_path, entries)

    assert not report.ok
    assert report.mismatched == ("Dataset.xlsx",)
    assert report.missing == ()


def test_detects_a_missing_file(tmp_path: Path) -> None:
    write_files(tmp_path, FILES)
    entries = build_manifest(tmp_path, FILES)
    (tmp_path / "images/team14_wrist_watch (1).jpg").unlink()

    report = verify_manifest(tmp_path, entries)

    assert report.missing == ("images/team14_wrist_watch (1).jpg",)
    assert report.mismatched == ()


@pytest.mark.parametrize(
    "path", ["/etc/passwd", "../outside.jpg", "images/../../outside.jpg", "images/./a.jpg"]
)
def test_rejects_unsafe_paths(path: str) -> None:
    with pytest.raises(ManifestError, match="unsafe path"):
        parse_manifest(f"{EMPTY_MD5}  {path}\n")


@pytest.mark.parametrize(
    "line",
    [
        "not-a-hash  a.jpg",
        f"{EMPTY_MD5} a.jpg",
        f"{EMPTY_MD5.upper()}  a.jpg",
        f"{EMPTY_MD5}  ",
    ],
)
def test_rejects_malformed_lines_with_their_line_number(line: str) -> None:
    with pytest.raises(ManifestError, match="line 2"):
        parse_manifest(f"{EMPTY_MD5}  ok.jpg\n{line}\n")


def test_rejects_duplicate_paths() -> None:
    with pytest.raises(ManifestError, match="duplicate"):
        parse_manifest(f"{EMPTY_MD5}  a.jpg\n{EMPTY_MD5}  a.jpg\n")


def test_rejects_paths_that_differ_only_in_case() -> None:
    # On macOS both would resolve to one file, so the second line could never be checked.
    with pytest.raises(ManifestError, match="duplicate"):
        parse_manifest(f"{EMPTY_MD5}  images/a.jpg\n{EMPTY_MD5}  images/A.JPG\n")


def test_build_rejects_paths_that_differ_only_in_case(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="duplicate"):
        build_manifest(tmp_path, ["a.jpg", "A.jpg"])


@pytest.mark.parametrize("char", ["\x0c", "\x0b", "\x1c", "\x85", " ", "\t"])
def test_rejects_non_printable_characters_that_would_split_lines(char: str) -> None:
    with pytest.raises(ManifestError, match="unsafe path"):
        build_manifest(Path("."), [f"images/a{char}b.jpg"])


def test_skips_blank_lines() -> None:
    assert parse_manifest(f"\n{EMPTY_MD5}  a.jpg\n\n") == [ManifestEntry(EMPTY_MD5, "a.jpg")]


def test_refuses_a_symlink_that_leaves_the_root(tmp_path: Path) -> None:
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"secret")
    root = tmp_path / "root"
    root.mkdir()
    (root / "link.jpg").symlink_to(outside)

    with pytest.raises(ManifestError, match="outside the root"):
        verify_manifest(root, [ManifestEntry(md5(b"secret"), "link.jpg")])


def test_tracked_files_ignores_untracked_and_os_junk(make_git_repo: MakeGitRepo) -> None:
    root = make_git_repo(FILES, untracked={"images/.DS_Store": b"junk", "images/new.jpg": b"n"})

    assert tracked_files(root, ["Dataset.xlsx", "images"]) == sorted(FILES)


def test_tracked_files_respects_pathspecs(make_git_repo: MakeGitRepo) -> None:
    root = make_git_repo(FILES)

    assert tracked_files(root, ["images"]) == sorted(p for p in FILES if p.startswith("images/"))
