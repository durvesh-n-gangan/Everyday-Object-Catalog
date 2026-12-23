"""Shared test fixtures."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

from helpers import MakeGitRepo, write_files

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def make_git_repo(tmp_path: Path) -> MakeGitRepo:
    """Create a git repository whose index holds `files`; `untracked` files stay out of it."""

    def _make(files: Mapping[str, bytes], untracked: Mapping[str, bytes] | None = None) -> Path:
        root = tmp_path / "repo"
        root.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        write_files(root, files)
        subprocess.run(["git", "add", "--", *files], cwd=root, check=True)
        write_files(root, untracked or {})
        return root

    return _make
