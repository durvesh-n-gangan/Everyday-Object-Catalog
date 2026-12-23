"""Checks that a cleaned table is safe to train on."""

from __future__ import annotations

from collections.abc import Collection

import pandas as pd

from object_search.domain.invariants import identity_conflicts
from object_search.domain.records import COLUMNS

TEAM_PATTERN = r"(?i)team[_ ]?(\d+)"
IMAGE_PATH_PATTERN = r"images/[^/\\]+"
_MAY_BE_EMPTY = frozenset({"original_image_id", "extra_attributes"})


class DataContractError(ValueError):
    """The data breaks a rule the rest of the pipeline relies on."""


def team_numbers(image_paths: pd.Series) -> pd.Series:
    """Team number taken from each photo's file name ("0" when it has none)."""
    return image_paths.str.extract(TEAM_PATTERN)[0].fillna("0")


def check_image_paths(image_paths: pd.Series) -> None:
    bad = image_paths[~image_paths.str.fullmatch(IMAGE_PATH_PATTERN)]
    if not bad.empty:
        raise DataContractError(
            f"{len(bad)} image paths are not plain files under images/, e.g. {list(bad[:3])}"
        )


def check_clean_table(table: pd.DataFrame, allowed_splits: Collection[str]) -> None:
    """Raise DataContractError if `table` breaks any rule of a cleaned dataset version."""
    if tuple(table.columns) != COLUMNS:
        raise DataContractError(f"columns must be {COLUMNS}, got {tuple(table.columns)}")
    check_image_paths(table["image_path"])
    if table["image_path"].duplicated().any():
        raise DataContractError("an image appears in more than one row")
    for column in COLUMNS:
        if column not in _MAY_BE_EMPTY and table[column].isna().any():
            raise DataContractError(f"column {column!r} has empty cells")
    unknown = set(table["split"]) - set(allowed_splits)
    if unknown:
        raise DataContractError(f"unexpected split values: {sorted(unknown)}")

    ids = table["instance_id"]
    for name, values in (
        ("class", table["class_label"]),
        ("team", team_numbers(table["image_path"])),
        ("split", table["split"]),
    ):
        conflicts = identity_conflicts(zip(ids, values, strict=True))
        if conflicts:
            sample = dict(list(conflicts.items())[:3])
            raise DataContractError(
                f"{len(conflicts)} objects have more than one {name}, e.g. {sample}"
            )
