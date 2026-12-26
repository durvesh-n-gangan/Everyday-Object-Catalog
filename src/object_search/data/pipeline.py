"""Run the v1 cleaning steps in their original order and write the outputs.

Reproduces `clean_dataset.py` cell for cell (checked against its output on 23 Nov 2026), but
reads its rules from `data/reference/` and never moves files unless asked to.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from object_search.data.attributes import (
    attribute_vocabulary,
    normalize_attributes,
    vocabulary_yaml,
)
from object_search.data.audit import build_audit
from object_search.data.captions import fill_captions
from object_search.data.contracts import check_clean_table
from object_search.data.corrections import (
    ATTRIBUTES_FILE,
    CAPTIONS_FILE,
    CLASS_NAMES_FILE,
    CORRECTIONS_FILE,
    VALUE_NAMES_FILE,
    apply_attributes,
    apply_captions,
    apply_corrections,
    load_attributes,
    load_captions,
    load_class_names,
    load_corrections,
    load_value_names,
    merge_values,
    rename_classes,
)
from object_search.data.dedupe import (
    QuarantineEntry,
    drop_removed_rows,
    plan_quarantine,
    read_quarantine_log,
)
from object_search.data.ingest import normalize, read_raw
from object_search.data.instances import assign_instances
from object_search.data.labels import assign_classes, load_label_rules
from object_search.data.split import split_v1
from object_search.domain.records import COLUMNS

RAW_SHEET = Path("Dataset.xlsx")
IMAGE_DIR = Path("images")
QUARANTINE_DIR = Path("duplicates_removed")
REFERENCE_DIR = Path("data") / "reference"
QUARANTINE_LOG = "quarantined_duplicates.csv"
V1_OUTPUT_DIR = Path("data") / "processed" / "v1"
V1_SPLITS = ("train", "val")
OUTPUT_FILES = ("clean.csv", "class_mapping.csv", "attributes.yaml", "audit.md")

# Raw labels whose class was decided by looking at the photos.
VISUALLY_RESOLVED = frozenset(
    {
        "bottle", "brush", "pill", "footwear", "Earpods_headphones", "clothing_shoes",
        "footwear_shoes", "personal_care_deodorant", "shampoo", "food_storage_kettle",
        "bathroom_tumbler",
    }
)  # fmt: skip


@dataclass(frozen=True)
class CleanResult:
    table: pd.DataFrame
    input_rows: int
    dropped_rows: tuple[str, ...]
    duplicate_plan: tuple[QuarantineEntry, ...]
    single_object_classes: tuple[str, ...]


def clean_v1(root: Path) -> CleanResult:
    reference = root / REFERENCE_DIR
    raw = read_raw(root / RAW_SHEET)
    table = normalize(raw)
    referenced = {path.removeprefix("images/") for path in table["image_path"]}
    plan = tuple(plan_quarantine(root / IMAGE_DIR, referenced))
    quarantined = {entry.removed for entry in read_quarantine_log(reference / QUARANTINE_LOG)}
    table, dropped = drop_removed_rows(table, root, quarantined)
    table = assign_classes(table, load_label_rules(reference))
    table = normalize_attributes(table)
    table = assign_instances(table)
    table = fill_captions(table)
    split, single_object_classes = split_v1(table)
    table = table.assign(split=split)
    clean = table[list(COLUMNS)].sort_values(["class_label", "image_path"]).reset_index(drop=True)
    check_clean_table(clean, V1_SPLITS)
    return CleanResult(clean, len(raw), dropped, plan, single_object_classes)


def corrected_table(root: Path, v1: pd.DataFrame) -> pd.DataFrame:
    """The table v2 and its review start from: v1 with class names, attributes, labels and
    captions corrected.

    Captions come last: a photo that changes class gets its caption rebuilt from its attributes,
    and a corrected caption must win over that.
    """
    reference = root / REFERENCE_DIR
    renamed = rename_classes(v1, load_class_names(reference / CLASS_NAMES_FILE))
    merged = merge_values(renamed, load_value_names(reference / VALUE_NAMES_FILE))
    described = apply_attributes(merged, load_attributes(reference / ATTRIBUTES_FILE))
    relabeled = apply_corrections(described, load_corrections(reference / CORRECTIONS_FILE))
    return apply_captions(relabeled, load_captions(reference / CAPTIONS_FILE))


def table_to_csv(table: pd.DataFrame) -> str:
    return table.to_csv(index=False, lineterminator="\n")


def class_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Rows per (raw label, class), with how each mapping was decided."""
    summary = (
        table.groupby(["raw_class_label", "class_label", "off_pool"])
        .size()
        .reset_index(name="rows")
    )
    summary["basis"] = [
        "visual_inspection"
        if raw in VISUALLY_RESOLVED
        else "kept_off_pool"
        if off_pool
        else "name_normalization"
        for raw, off_pool in zip(summary["raw_class_label"], summary["off_pool"], strict=True)
    ]
    return summary.sort_values(
        ["rows", "raw_class_label", "class_label"], ascending=[False, True, True]
    ).reset_index(drop=True)


def write_outputs(result: CleanResult, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    texts = {
        "clean.csv": table_to_csv(result.table),
        "class_mapping.csv": table_to_csv(class_summary(result.table)),
        "attributes.yaml": vocabulary_yaml(attribute_vocabulary(result.table["attributes"])),
        "audit.md": build_audit(result),
    }
    paths = []
    for name in OUTPUT_FILES:
        path = output_dir / name
        path.write_text(texts[name], encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
