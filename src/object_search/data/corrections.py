"""Label corrections that apply from dataset version 2 on.

v1 is frozen because the saved models and reported results rest on it, so photos found to be
mislabeled are corrected here and not in the tables v1 is built from. Listing a photo settles
its class: it is no longer flagged for review, and training stops excluding it. A photo that
fits no class is listed with `leave_out` as its class, and v2 does not contain it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from object_search.data.captions import synthesize_caption
from object_search.data.contracts import DataContractError, team_numbers

CORRECTIONS_FILE = "v2_corrections.csv"
CORRECTION_COLUMNS = ("image_path", "class_label", "note")
LEAVE_OUT = "leave_out"  # in place of a class: the photo fits none


def load_corrections(path: Path) -> pd.DataFrame:
    """Read and validate the corrections (an empty table if the file is absent)."""
    if not path.is_file():
        return pd.DataFrame(columns=list(CORRECTION_COLUMNS))
    corrections = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(corrections.columns) != CORRECTION_COLUMNS:
        raise DataContractError(f"{path.name} columns must be {CORRECTION_COLUMNS}")
    repeated = corrections["image_path"][corrections["image_path"].duplicated()]
    if not repeated.empty:
        raise DataContractError(f"{path.name} lists {list(repeated[:3])} more than once")
    return corrections


def apply_corrections(table: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """Give each listed photo its corrected class, or drop it if it is to be left out.

    A photo that changes class becomes an object of its own, because its old group belongs to
    the old class. Its caption named the old class too, so it is rebuilt from the attributes.
    """
    unknown = sorted(set(corrections["image_path"]) - set(table["image_path"]))
    if unknown:
        raise DataContractError(f"corrections name photos not in the table: {unknown[:3]}")
    left_out = corrections["class_label"] == LEAVE_OUT
    relabeled = corrections[~left_out]
    new_classes = sorted(set(relabeled["class_label"]) - set(table["class_label"]))
    if new_classes:
        raise DataContractError(f"corrections name classes not in the table: {new_classes[:3]}")

    out = table.set_index("image_path")
    teams = team_numbers(pd.Series(out.index, index=out.index))
    for path, class_label in zip(relabeled["image_path"], relabeled["class_label"], strict=True):
        out.loc[path, "needs_review"] = False
        if out.loc[path, "class_label"] == class_label:
            continue
        out.loc[path, "class_label"] = class_label
        out.loc[path, "instance_id"] = _next_object(out["instance_id"], teams[path], class_label)
        out.loc[path, "instance_id_source"] = "correction"
        out.loc[path, "caption"] = synthesize_caption(out.loc[path, "attributes"], class_label)
        out.loc[path, "caption_source"] = "derived"
    return (
        out.drop(index=corrections["image_path"][left_out])
        .reset_index()[list(table.columns)]
        .sort_values(["class_label", "image_path"])
        .reset_index(drop=True)
    )


def _next_object(instance_ids: pd.Series, team: str, class_label: str) -> str:
    prefix = f"Team{team}_{class_label}_"
    used = instance_ids[instance_ids.str.startswith(prefix)].str.removeprefix(prefix)
    numbers = [int(number) for number in used if number.isdigit()]
    return f"{prefix}{max(numbers, default=0) + 1:02d}"
