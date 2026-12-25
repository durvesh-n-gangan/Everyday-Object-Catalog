"""The committed v2 dataset must be exactly what the pipeline builds from data/reference/."""

from __future__ import annotations

from pathlib import Path

import pytest

from object_search.cli import main

FILES = ("clean.csv", "photo_ids.csv", "split_change.md")


@pytest.mark.data
def test_the_released_v2_matches_a_fresh_build(repo_root: Path, tmp_path: Path) -> None:
    released = repo_root / "data" / "processed" / "v2"

    code = main(
        ["clean", "--root", str(repo_root), "--version", "v2", "--write", "--output", str(tmp_path)]
    )

    assert code == 0
    for name in FILES:
        assert (tmp_path / name).read_bytes() == (released / name).read_bytes(), name
