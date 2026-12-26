"""`objsearch review`: contact sheets for the object review, and progress against the S6 gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from object_search.data.contracts import DataContractError
from object_search.data.pipeline import REFERENCE_DIR, clean_v1, corrected_table
from object_search.data.review import (
    import_review_template,
    load_instance_overrides,
    review_status,
    write_review_sheets,
)

OVERRIDES_FILE = "instance_overrides.csv"
TRAINING_ONLY_FILE = "training_only.csv"
DEFAULT_SHEETS_DIR = Path("artifacts") / "review"


def configure(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", required=True, metavar="ACTION")
    sheets = actions.add_parser("sheets", help="write contact sheets and a review template")
    sheets.add_argument("--team", required=True, help="team number, e.g. 16")
    sheets.add_argument("--output", type=Path, default=None, help="default ROOT/artifacts/review")
    sheets.add_argument(
        "--force", action="store_true", help="replace an existing (possibly filled-in) template"
    )
    load = actions.add_parser("import", help="merge a filled template into the overrides file")
    load.add_argument("--team", required=True, help="team number, e.g. 16")
    load.add_argument("--template", type=Path, default=None, help="default: the sheets template")
    status = actions.add_parser("status", help="show review progress against the S6 gate")
    for sub in (sheets, load, status):
        sub.add_argument("--root", type=Path, default=Path("."), help="repository root")


def run(args: argparse.Namespace) -> int:
    try:
        if args.action == "import":
            return _import(args)
        table = corrected_table(args.root, clean_v1(args.root).table)
        if args.action == "sheets":
            out_dir = (args.output or args.root / DEFAULT_SHEETS_DIR) / f"team{args.team}"
            written = write_review_sheets(table, args.root, args.team, out_dir, force=args.force)
            for path in written:
                print(f"wrote {path}")
            return 0
        overrides = load_instance_overrides(args.root / REFERENCE_DIR / OVERRIDES_FILE)
        held = load_instance_overrides(args.root / REFERENCE_DIR / TRAINING_ONLY_FILE)
        status = review_status(table, overrides, held)
    except (DataContractError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"reviewed photos: {len(overrides)}")
    print(f"training-only photos: {len(held)}")
    if status.gate_met:
        print("S6 gate met: `objsearch clean --version v2 --write` can release v2")
        return 0
    print("S6 gate not met:")
    for problem in status.problems:
        print(f"  - {problem}")
    return 1


def _import(args: argparse.Namespace) -> int:
    template = args.template or (
        args.root / DEFAULT_SHEETS_DIR / f"team{args.team}" / f"team{args.team}_review.csv"
    )
    overrides = args.root / REFERENCE_DIR / OVERRIDES_FILE
    count = import_review_template(template, overrides)
    print(f"imported {count} reviewed photos from {template} into {overrides}")
    print("run `objsearch review status` to see progress against the S6 gate")
    return 0
