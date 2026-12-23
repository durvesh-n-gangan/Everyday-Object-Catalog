"""The tracked dataset must match data/MANIFEST.md5 exactly."""

from __future__ import annotations

from pathlib import Path

import pytest

from object_search.data.manifest import parse_manifest, tracked_files, verify_manifest

pytestmark = pytest.mark.data

DATA_PATHSPECS = ["Dataset.xlsx", "images"]
TRACKED_DATA_FILES = 11_849  # Dataset.xlsx + 11,848 photos


def test_tracked_data_matches_the_manifest(repo_root: Path) -> None:
    entries = parse_manifest((repo_root / "data" / "MANIFEST.md5").read_text())

    report = verify_manifest(repo_root, entries)

    assert report.ok, f"missing={report.missing[:5]} mismatched={report.mismatched[:5]}"
    assert report.checked == TRACKED_DATA_FILES


def test_manifest_lists_every_tracked_data_file(repo_root: Path) -> None:
    entries = parse_manifest((repo_root / "data" / "MANIFEST.md5").read_text())

    assert [entry.path for entry in entries] == tracked_files(repo_root, DATA_PATHSPECS)
