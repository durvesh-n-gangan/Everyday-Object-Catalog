"""What a model can predict: its class list and attribute values, and the rows it learns from.

D2 is every photo in a dataset version; D1 is its Team16 subset. Both share one split.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from object_search.data.contracts import check_image_paths, team_numbers

ATTRIBUTE_GROUPS = ("color", "material", "condition", "size")
DATASETS = ("D1", "D2")
D1_TEAM = "16"
UNKNOWN = "unknown"
IGNORE_INDEX = -100  # unknown, rare or unseen values: left out of the loss and the metrics
MIN_SUPPORT = 5

PROCESSED_DIR = Path("data") / "processed"
EXCLUDED_IMAGES = Path("data") / "reference" / "excluded_images.csv"


@dataclass(frozen=True)
class LabelSpace:
    class_names: tuple[str, ...]
    attributes: Mapping[str, tuple[str, ...]]  # group -> values; key order is head order

    def class_targets(self, class_labels: Sequence[str]) -> list[int]:
        index = {name: i for i, name in enumerate(self.class_names)}
        unknown = sorted(set(class_labels) - set(index))
        if unknown:
            raise ValueError(f"classes not in the label space: {unknown[:5]}")
        return [index[label] for label in class_labels]

    def attribute_targets(self, attributes: str) -> list[int]:
        """One index per group, or IGNORE_INDEX where the value is not one the model predicts."""
        found = parse_attributes(attributes)
        return [
            values.index(found[group]) if found.get(group) in values else IGNORE_INDEX
            for group, values in self.attributes.items()
        ]


def clean_table_path(root: Path, version: str) -> Path:
    return root / PROCESSED_DIR / version / "clean.csv"


def load_table(root: Path, version: str) -> pd.DataFrame:
    """A cleaned dataset version without the photos excluded as mislabeled.

    An excluded photo comes back once its label is corrected, which clears `needs_review`.
    """
    table = pd.read_csv(clean_table_path(root, version))
    check_image_paths(table["image_path"])
    excluded = pd.read_csv(root / EXCLUDED_IMAGES)["image_path"]
    dropped = table["image_path"].isin(excluded) & table["needs_review"]
    return table[~dropped].reset_index(drop=True)


def select_dataset(table: pd.DataFrame, dataset: str) -> pd.DataFrame:
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    if dataset == "D2":
        return table
    return table[team_numbers(table["image_path"]) == D1_TEAM].reset_index(drop=True)


def build_label_space(table: pd.DataFrame, min_support: int = MIN_SUPPORT) -> LabelSpace:
    """Classes come from the whole table; attribute values only from its train split.

    Values with fewer than `min_support` train photos are left out, and so is a group with no
    value left (its prediction head would have zero width).
    """
    train = table.loc[table["split"] == "train", "attributes"].map(parse_attributes)
    attributes = {}
    for group in ATTRIBUTE_GROUPS:
        counts = train.map(lambda found, group=group: found.get(group, UNKNOWN)).value_counts()
        values = sorted(v for v, n in counts.items() if v != UNKNOWN and n >= min_support)
        if values:
            attributes[group] = tuple(values)
    return LabelSpace(tuple(sorted(table["class_label"].unique())), attributes)


def parse_attributes(attributes: str) -> dict[str, str]:
    """`color:red;size:small` -> `{"color": "red", "size": "small"}`."""
    return dict(pair.split(":", 1) for pair in str(attributes).split(";") if ":" in pair)
