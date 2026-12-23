"""Read the raw annotation spreadsheet and normalize it."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from object_search.data.contracts import DataContractError, check_image_paths

REQUIRED_COLUMNS = ("image_path", "class_label", "attributes", "caption", "instance_id")
STRAY_ID_COLUMN = "Unnamed: 5"  # some teams typed their id into an unnamed 6th column


def read_raw(path: Path) -> pd.DataFrame:
    table = pd.read_excel(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
    if missing:
        raise DataContractError(f"{path} is missing columns: {', '.join(missing)}")
    return table


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix path separators, fold the stray id column into instance_id, keep the raw label."""
    table = raw.copy()
    table["image_path"] = (
        table["image_path"].astype(str).str.replace("\\", "/", regex=False).str.strip()
    )
    check_image_paths(table["image_path"])
    if STRAY_ID_COLUMN in table.columns:
        fill = table["instance_id"].isna() & table[STRAY_ID_COLUMN].notna()
        table.loc[fill, "instance_id"] = table.loc[fill, STRAY_ID_COLUMN]
        table = table.drop(columns=[STRAY_ID_COLUMN])
    table["raw_class_label"] = table["class_label"].astype(str).str.strip()
    return table
