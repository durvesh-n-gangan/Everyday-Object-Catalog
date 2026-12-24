"""Typed view of one row of the cleaned annotation table written by `clean_dataset.py`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

SPLITS = frozenset({"train", "val", "test"})
CAPTION_SOURCES = frozenset({"original", "derived", "corrected"})
FLAG_COLUMNS = ("off_pool", "needs_review")

# Columns that may be empty in the spreadsheet, and what an empty cell becomes.
_EMPTY_CELL_DEFAULTS: Mapping[str, str | None] = {
    "original_image_id": None,
    "extra_attributes": "",
}


@dataclass(frozen=True)
class ImageRecord:
    """One photo with its cleaned labels; field order matches the cleaned table's columns."""

    image_path: str
    class_label: str
    attributes: str
    caption: str
    split: str
    instance_id: str
    extra_attributes: str
    off_pool: bool
    needs_review: bool
    caption_source: str
    instance_id_source: str
    original_image_id: str | None
    raw_class_label: str

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {sorted(SPLITS)}, got {self.split!r}")
        if self.caption_source not in CAPTION_SOURCES:
            raise ValueError(
                f"caption_source must be one of {sorted(CAPTION_SOURCES)}, "
                f"got {self.caption_source!r}"
            )
        for flag in FLAG_COLUMNS:
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be True or False, got {getattr(self, flag)!r}")

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> ImageRecord:
        """Build a record from a table row (e.g. a pandas row), where empty cells are NaN."""
        missing = [name for name in COLUMNS if name not in row]
        if missing:
            raise ValueError(f"row is missing columns: {', '.join(missing)}")
        return cls(**{name: _cell_value(name, row[name]) for name in COLUMNS})


COLUMNS: tuple[str, ...] = tuple(field.name for field in fields(ImageRecord))


def _cell_value(column: str, value: Any) -> Any:
    if _is_empty(value):
        if column in _EMPTY_CELL_DEFAULTS:
            return _EMPTY_CELL_DEFAULTS[column]
        raise ValueError(f"column {column!r} must not be empty")
    if column in FLAG_COLUMNS and isinstance(value, np.bool_):
        return bool(value)  # pandas hands back numpy booleans
    return value


def _is_empty(value: Any) -> bool:
    """True for None, NaN and pandas.NA, the ways a spreadsheet's empty cell arrives."""
    if value is None:
        return True
    try:
        return bool(value != value)  # NaN is the only value not equal to itself
    except TypeError:
        return True  # pandas.NA refuses to become a bool
