"""`objsearch clean`: rebuild the cleaned dataset (v1) from Dataset.xlsx and data/reference/."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd

from object_search.data.contracts import DataContractError
from object_search.data.dedupe import (
    QuarantineEntry,
    apply_quarantine,
    read_quarantine_log,
    write_quarantine_log,
)
from object_search.data.instances import photo_ids
from object_search.data.pipeline import (
    IMAGE_DIR,
    QUARANTINE_DIR,
    QUARANTINE_LOG,
    REFERENCE_DIR,
    V1_OUTPUT_DIR,
    CleanResult,
    clean_v1,
    corrected_table,
    table_to_csv,
    write_outputs,
)
from object_search.data.review import (
    apply_instance_overrides,
    check_v2_table,
    load_instance_overrides,
    review_status,
)
from object_search.data.review_cli import OVERRIDES_FILE, TRAINING_ONLY_FILE
from object_search.data.split import split_v2

V2_OUTPUT_DIR = Path("data") / "processed" / "v2"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root", type=Path, default=Path("."), help="repository root (default: current folder)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"where --write puts the outputs (default: ROOT/{V1_OUTPUT_DIR.as_posix()})",
    )
    parser.add_argument(
        "--version",
        choices=["v1", "v2"],
        default="v1",
        help="v1 = frozen 80/20 split; v2 = reviewed objects with a test split (needs the S6 gate)",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--write", action="store_true", help="write clean.csv and the summaries (default: report)"
    )
    action.add_argument(
        "--quarantine",
        action="store_true",
        help=f"move byte-identical duplicate photos to {QUARANTINE_DIR}/ and log them",
    )


def run(args: argparse.Namespace) -> int:
    if args.quarantine and args.version != "v1":
        print("error: --quarantine cannot be combined with --version v2", file=sys.stderr)
        return 2
    try:
        result = clean_v1(args.root)
        if args.quarantine:
            return _quarantine(args.root, result)
        if args.version == "v2":
            return _release_v2(args.root, result, args.output, args.write)
        _report(result)
        if not args.write:
            return 0
        if result.duplicate_plan:
            print("error: duplicate photos found; run with --quarantine first", file=sys.stderr)
            return 1
        for path in write_outputs(result, args.output or args.root / V1_OUTPUT_DIR):
            print(f"wrote {path}")
        return 0
    except (DataContractError, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _report(result: CleanResult) -> None:
    table = result.table
    print(
        f"{len(table)} rows from {result.input_rows} "
        f"({len(result.dropped_rows)} dropped as quarantined duplicates)"
    )
    print(f"{table['class_label'].nunique()} classes, {table['instance_id'].nunique()} objects")
    print(f"split: {table['split'].value_counts().to_dict()}")
    if result.duplicate_plan:
        print(f"{len(result.duplicate_plan)} duplicate photos are still in {IMAGE_DIR}/")


def _release_v2(root: Path, result: CleanResult, output: Path | None, write: bool) -> int:
    out_dir = output or root / V2_OUTPUT_DIR
    if write and out_dir.resolve() == (root / V1_OUTPUT_DIR).resolve():
        print("error: v2 must not be written into the frozen v1 folder", file=sys.stderr)
        return 2
    overrides = load_instance_overrides(root / REFERENCE_DIR / OVERRIDES_FILE)
    held = load_instance_overrides(root / REFERENCE_DIR / TRAINING_ONLY_FILE)
    corrected = corrected_table(root, result.table)
    status = review_status(corrected, overrides, held)
    if not status.gate_met:
        print("error: v2 cannot be released until the S6 review gate is met:", file=sys.stderr)
        for problem in status.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    table, verified = apply_instance_overrides(corrected, overrides, held)
    table = table.assign(split=split_v2(table, verified))
    check_v2_table(table)
    change = describe_split_change(result.table, table)
    print(change, end="")
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "clean.csv").write_text(table_to_csv(table), encoding="utf-8", newline="\n")
        photos = table[["image_path", "instance_id"]].assign(photo_id=photo_ids(table))
        (out_dir / "photo_ids.csv").write_text(table_to_csv(photos), encoding="utf-8", newline="\n")
        (out_dir / "split_change.md").write_text(change, encoding="utf-8", newline="\n")
        print(f"wrote {out_dir}")
    return 0


def describe_split_change(v1: pd.DataFrame, v2: pd.DataFrame) -> str:
    before = v1.set_index("image_path")["split"]
    after = v2.set_index("image_path")["split"]
    moved = int((before.loc[after.index] != after).sum())
    verified = v2.loc[v2["instance_id_source"] == "override", "instance_id"].nunique()
    return (
        "# Split change, v1 -> v2\n\n"
        f"- v1: {before.value_counts().to_dict()}\n"
        f"- v2: {after.value_counts().to_dict()}\n"
        f"- photos whose split changed: {moved} of {len(after)}\n"
        f"- photos left out: {len(before) - len(after)}\n"
        f"- verified objects: {verified}\n"
    )


def _quarantine(root: Path, result: CleanResult) -> int:
    if not result.duplicate_plan:
        print("no duplicate photos to quarantine")
        return 0
    log = root / REFERENCE_DIR / QUARANTINE_LOG
    logged = read_quarantine_log(log)

    def record(entry: QuarantineEntry) -> None:  # log each move as soon as it happens
        logged.append(entry)
        write_quarantine_log(log, logged)

    moved = apply_quarantine(
        result.duplicate_plan, root / IMAGE_DIR, root / QUARANTINE_DIR, on_moved=record
    )
    print(f"moved {len(moved)} duplicate photos to {QUARANTINE_DIR}/ and logged them in {log}")
    print("rerun with --write, and rebuild data/MANIFEST.md5 with `objsearch data manifest`")
    return 0
