"""Map raw class labels to canonical classes using the tracked reference tables.

`data/reference/class_mapping.csv` gives one class per raw label. A few raw labels were found
to mix objects, so `image_class_overrides.csv` gives their class photo by photo.
`excluded_images.csv` lists photos whose content contradicts their label: v1 keeps them,
flagged for review, and training drops them when it loads the data. From v2 on, photos listed in
`v2_corrections.csv` get their right class and are used (see `corrections.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from object_search.data.contracts import DataContractError

Resolution = tuple[str, bool, bool]  # class_label, off_pool, needs_review
ImageOverride = tuple[str, bool, bool, str]  # ... plus the raw label it was written for


@dataclass(frozen=True)
class LabelRules:
    by_raw_label: Mapping[str, Resolution]
    by_image: Mapping[str, ImageOverride]
    per_image_raw_labels: frozenset[str]
    excluded: Mapping[str, str]  # image_path -> reason


def load_label_rules(reference_dir: Path) -> LabelRules:
    mapping = pd.read_csv(reference_dir / "class_mapping.csv")
    overrides = pd.read_csv(reference_dir / "image_class_overrides.csv")
    excluded = pd.read_csv(reference_dir / "excluded_images.csv")
    for name, frame, key in (
        ("class_mapping.csv", mapping, "raw_class_label"),
        ("image_class_overrides.csv", overrides, "image_path"),
        ("excluded_images.csv", excluded, "image_path"),
    ):
        repeated = frame[key][frame[key].duplicated()]
        if not repeated.empty:
            raise DataContractError(f"{name} lists {list(repeated[:3])} more than once")

    per_image = frozenset(overrides["raw_class_label"])
    both = per_image & set(mapping["raw_class_label"])
    if both:
        raise DataContractError(f"raw labels in both reference tables: {sorted(both)}")
    return LabelRules(
        by_raw_label=MappingProxyType(_resolutions(mapping, "raw_class_label")),
        by_image=MappingProxyType(
            {
                path: (*resolution, raw)
                for (path, resolution), raw in zip(
                    _resolutions(overrides, "image_path").items(),
                    overrides["raw_class_label"],
                    strict=True,
                )
            }
        ),
        per_image_raw_labels=per_image,
        excluded=MappingProxyType(
            dict(zip(excluded["image_path"], excluded["reason"], strict=True))
        ),
    )


def assign_classes(table: pd.DataFrame, rules: LabelRules) -> pd.DataFrame:
    """Add class_label, off_pool and needs_review; every row must resolve."""
    resolved = [
        _resolve(raw, path, rules)
        for raw, path in zip(table["raw_class_label"], table["image_path"], strict=True)
    ]
    out = table.copy()
    out["class_label"] = [r[0] for r in resolved]
    out["off_pool"] = [r[1] for r in resolved]
    out["needs_review"] = [
        r[2] or path in rules.excluded for r, path in zip(resolved, out["image_path"], strict=True)
    ]
    stale = sorted((set(rules.by_image) | set(rules.excluded)) - set(out["image_path"]))
    if stale:
        raise DataContractError(
            f"reference tables name {len(stale)} photos that are not in the table, e.g. {stale[:3]}"
        )
    return out


def _resolutions(frame: pd.DataFrame, key: str) -> dict[str, Resolution]:
    return {
        str(k): (str(c), bool(o), bool(r))
        for k, c, o, r in zip(
            frame[key], frame["class_label"], frame["off_pool"], frame["needs_review"], strict=True
        )
    }


def _resolve(raw: str, path: str, rules: LabelRules) -> Resolution:
    if raw in rules.per_image_raw_labels:
        found = rules.by_image.get(path)
        if found is None:
            raise DataContractError(f"{path} has raw label {raw!r}, which needs a per-photo class")
        class_label, off_pool, needs_review, override_raw = found
        if override_raw != raw:
            raise DataContractError(
                f"override for {path} was written for raw label {override_raw!r}, not {raw!r}"
            )
        return class_label, off_pool, needs_review
    if raw in rules.by_raw_label:
        return rules.by_raw_label[raw]
    raise DataContractError(f"raw label {raw!r} ({path}) is not in class_mapping.csv")
