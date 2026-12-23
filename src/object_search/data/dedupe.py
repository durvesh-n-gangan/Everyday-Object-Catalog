"""Find byte-identical photos, plan their quarantine, and drop rows whose photo was removed.

Planning never touches files. Moving duplicates is a separate, explicit call.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from object_search.data.contracts import DataContractError
from object_search.data.manifest import compute_md5

QUARANTINE_COLUMNS = ("removed", "kept", "was_referenced")


@dataclass(frozen=True)
class QuarantineEntry:
    removed: str
    kept: str
    was_referenced: bool


def plan_quarantine(image_dir: Path, referenced: set[str]) -> list[QuarantineEntry]:
    """For every group of identical files keep one (a referenced one if possible)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for path in sorted(image_dir.iterdir()):
        if path.is_file():
            groups[compute_md5(path)].append(path.name)
    plan: list[QuarantineEntry] = []
    for digest in sorted(groups):
        names = groups[digest]
        if len(names) < 2:
            continue
        in_use = sorted(name for name in names if name in referenced)
        keeper = in_use[0] if in_use else sorted(names)[0]
        plan.extend(
            QuarantineEntry(name, keeper, name in referenced) for name in names if name != keeper
        )
    return plan


def apply_quarantine(
    plan: Iterable[QuarantineEntry],
    image_dir: Path,
    quarantine_dir: Path,
    on_moved: Callable[[QuarantineEntry], None] | None = None,
) -> list[QuarantineEntry]:
    """Move each planned duplicate out of `image_dir`; returns the entries that were moved.

    Every source and target is checked before the first move, and `on_moved` is called after
    each move, so a failure part-way through never leaves an unrecorded move behind.
    """
    entries = list(plan)
    for entry in entries:
        target = quarantine_dir / entry.removed
        if target.exists():
            raise DataContractError(f"{target} already exists; refusing to overwrite it")
        if not (image_dir / entry.removed).is_file():
            raise DataContractError(f"{image_dir / entry.removed} is not a file")
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    for entry in entries:
        (image_dir / entry.removed).rename(quarantine_dir / entry.removed)
        moved.append(entry)
        if on_moved is not None:
            on_moved(entry)
    return moved


def read_quarantine_log(path: Path) -> list[QuarantineEntry]:
    if not path.is_file():
        return []
    log = pd.read_csv(path)
    return [
        QuarantineEntry(str(row.removed), str(row.kept), bool(row.was_referenced))
        for row in log.itertuples(index=False)
    ]


def write_quarantine_log(path: Path, entries: Iterable[QuarantineEntry]) -> None:
    rows = sorted({(e.removed, e.kept, e.was_referenced) for e in entries})
    pd.DataFrame(rows, columns=list(QUARANTINE_COLUMNS)).to_csv(
        path, index=False, lineterminator="\n"
    )


def drop_removed_rows(
    table: pd.DataFrame, root: Path, quarantined: set[str]
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Drop rows whose photo is gone; every missing photo must be a known quarantined file."""
    present = table["image_path"].map(lambda p: (root / p).is_file())
    missing = table.loc[~present, "image_path"]
    unexplained = sorted(p for p in missing if p.removeprefix("images/") not in quarantined)
    if unexplained:
        raise DataContractError(
            f"{len(unexplained)} photos are missing and were never quarantined, "
            f"e.g. {unexplained[:3]}"
        )
    return table[present].reset_index(drop=True), tuple(missing)
