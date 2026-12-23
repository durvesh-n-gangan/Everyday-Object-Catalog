"""`objsearch data`: build or verify the checksum manifest of the tracked dataset files."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from object_search.data.manifest import (
    ManifestError,
    build_manifest,
    format_manifest,
    parse_manifest,
    tracked_files,
    verify_manifest,
)

DEFAULT_MANIFEST = Path("data") / "MANIFEST.md5"
DEFAULT_PATHSPECS = ("Dataset.xlsx", "images")


def configure(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", required=True, metavar="ACTION")

    verify = actions.add_parser("verify", help="check every listed file against its checksum")
    _add_location_options(verify, flag="--manifest")

    manifest = actions.add_parser("manifest", help="rebuild the manifest from git-tracked files")
    _add_location_options(manifest, flag="--output")
    manifest.add_argument(
        "pathspecs",
        nargs="*",
        default=list(DEFAULT_PATHSPECS),
        help=f"git pathspecs to include (default: {' '.join(DEFAULT_PATHSPECS)})",
    )


def run(args: argparse.Namespace) -> int:
    manifest = args.manifest or args.root / DEFAULT_MANIFEST
    try:
        if args.action == "manifest":
            return _write_manifest(args.root, manifest, args.pathspecs)
        return _verify(args.root, manifest)
    except (ManifestError, OSError, UnicodeDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _add_location_options(parser: argparse.ArgumentParser, flag: str) -> None:
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="repository root (default: current folder)"
    )
    parser.add_argument(
        flag,
        dest="manifest",
        type=Path,
        default=None,
        help=f"manifest file (default: ROOT/{DEFAULT_MANIFEST.as_posix()})",
    )


def _write_manifest(root: Path, manifest: Path, pathspecs: list[str]) -> int:
    try:
        paths = tracked_files(root, pathspecs)
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        print(f"error: could not list tracked files with git: {error}", file=sys.stderr)
        return 2
    if not paths:
        print(f"error: no tracked files match: {' '.join(pathspecs)}", file=sys.stderr)
        return 2
    entries = build_manifest(root, paths)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(format_manifest(entries), encoding="utf-8", newline="\n")
    print(f"wrote {len(entries)} entries to {manifest}")
    return 0


def _verify(root: Path, manifest: Path) -> int:
    if not manifest.is_file():
        print(f"error: no manifest at {manifest}", file=sys.stderr)
        return 2
    report = verify_manifest(root, parse_manifest(manifest.read_text(encoding="utf-8")))
    for path in report.mismatched:
        print(f"MISMATCH  {path}", file=sys.stderr)
    for path in report.missing:
        print(f"MISSING   {path}", file=sys.stderr)
    if report.ok:
        print(f"{report.checked} files OK")
        return 0
    print(
        f"{len(report.mismatched)} changed and {len(report.missing)} missing "
        f"out of {report.checked} files",
        file=sys.stderr,
    )
    return 1
