"""Build and verify an MD5 manifest of the data files tracked in git.

The manifest uses `md5sum` format, one `<md5>  <relative path>` line per file, so on Linux it
can also be checked with `md5sum -c`. MD5 is used to detect accidental change, not tampering.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1 << 20
_LINE = re.compile(r"(?P<md5>[0-9a-f]{32})  (?P<path>.+)")
_UNSAFE_PARTS = frozenset({"", ".", ".."})


class ManifestError(ValueError):
    """The manifest is malformed or names a path outside the repository."""


@dataclass(frozen=True)
class ManifestEntry:
    md5: str
    path: str


@dataclass(frozen=True)
class VerificationReport:
    checked: int
    missing: tuple[str, ...]
    mismatched: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.mismatched


def compute_md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_files(root: Path, pathspecs: Sequence[str]) -> list[str]:
    """Return the files git tracks under `pathspecs`, relative to `root` and sorted."""
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", *pathspecs],
        capture_output=True,
        check=True,
    )
    return sorted(name for name in result.stdout.decode("utf-8").split("\0") if name)


def build_manifest(root: Path, relative_paths: Iterable[str]) -> list[ManifestEntry]:
    paths = sorted(set(relative_paths))
    seen: set[str] = set()
    for path in paths:  # validate everything before reading any file
        problem = _path_problem(path)
        if problem:
            raise ManifestError(f"unsafe path {path!r}: {problem}")
        if path.casefold() in seen:
            raise ManifestError(f"duplicate path {path!r} (differs from another only in case)")
        seen.add(path.casefold())
    base = root.resolve()
    return [ManifestEntry(compute_md5(_inside(base, path)), path) for path in paths]


def format_manifest(entries: Iterable[ManifestEntry]) -> str:
    return "".join(f"{entry.md5}  {entry.path}\n" for entry in entries)


def parse_manifest(text: str) -> list[ManifestEntry]:
    entries: list[ManifestEntry] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = _LINE.fullmatch(line)
        if match is None:
            raise ManifestError(f"line {number}: expected '<md5>  <path>', got {line!r}")
        path = match["path"]
        problem = _path_problem(path)
        if problem:
            raise ManifestError(f"line {number}: unsafe path {path!r}: {problem}")
        if path.casefold() in seen:
            raise ManifestError(f"line {number}: duplicate path {path!r} (case-insensitive)")
        seen.add(path.casefold())
        entries.append(ManifestEntry(match["md5"], path))
    return entries


def verify_manifest(root: Path, entries: Iterable[ManifestEntry]) -> VerificationReport:
    base = root.resolve()
    missing: list[str] = []
    mismatched: list[str] = []
    checked = 0
    for entry in entries:
        checked += 1
        path = _inside(base, entry.path)
        if not path.is_file():
            missing.append(entry.path)
        elif compute_md5(path) != entry.md5:
            mismatched.append(entry.path)
    return VerificationReport(checked, tuple(missing), tuple(mismatched))


def _path_problem(path: str) -> str | None:
    """Explain why `path` is not a plain relative POSIX path, or return None if it is."""
    if path.strip() != path:
        return "leading or trailing whitespace"
    if "\\" in path or not path.isprintable():
        return "contains a backslash or a non-printable character"
    if path.startswith("/"):
        return "absolute path"
    if any(part in _UNSAFE_PARTS for part in path.split("/")):
        return "empty, '.' or '..' segment"
    return None


def _inside(base: Path, relative: str) -> Path:
    """Resolve `relative` under `base`, refusing anything (e.g. a symlink) that leaves it."""
    resolved = (base / relative).resolve()
    if not resolved.is_relative_to(base):
        raise ManifestError(f"{relative!r} resolves outside the root ({resolved})")
    return resolved
