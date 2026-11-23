"""Helpers shared by test modules (importable because pytest puts tests/ on the path)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

MakeGitRepo = Callable[..., Path]


def write_files(root: Path, files: Mapping[str, bytes]) -> None:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
