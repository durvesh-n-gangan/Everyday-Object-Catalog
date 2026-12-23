"""Human-readable summary of a cleaned dataset version."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid an import cycle with pipeline.py
    from object_search.data.pipeline import CleanResult

MIN_OBJECTS_PER_CLASS = 12  # Milestone 1 rule
MAX_PHOTOS_PER_OBJECT = 5  # Milestone 1 rule


def build_audit(result: CleanResult) -> str:
    table = result.table
    split_counts = table["split"].value_counts().to_dict()
    objects_per_class = table.groupby("class_label")["instance_id"].nunique()
    photos_per_object = table.groupby("instance_id").size()
    words = table["caption"].str.split().str.len()
    off_pool = table[table["off_pool"]]
    lines = [
        "# Cleaned dataset audit (v1)",
        "",
        f"- rows: {len(table)} (input {result.input_rows}; {len(result.dropped_rows)} rows "
        "dropped because their photo was quarantined as a duplicate)",
        f"- classes: {table['class_label'].nunique()} "
        f"(from {table['raw_class_label'].nunique()} raw labels)",
        f"- off-pool rows: {len(off_pool)} across {off_pool['class_label'].nunique()} classes",
        f"- needs_review rows: {int(table['needs_review'].sum())}",
        f"- captions derived: {int((table['caption_source'] == 'derived').sum())}; "
        f"captions outside 5-12 words: {int(((words < 5) | (words > 12)).sum())}",
        f"- object id sources: {table['instance_id_source'].value_counts().to_dict()}",
        f"- split: {split_counts}; no object id in both splits",
        f"- single-object classes (all train): {list(result.single_object_classes)}",
        f"- objects with more than {MAX_PHOTOS_PER_OBJECT} photos: "
        f"{int((photos_per_object > MAX_PHOTOS_PER_OBJECT).sum())} "
        f"(max {int(photos_per_object.max())})",
        f"- classes with fewer than {MIN_OBJECTS_PER_CLASS} objects: "
        f"{int((objects_per_class < MIN_OBJECTS_PER_CLASS).sum())}",
        f"- duplicate photos still on disk: {len(result.duplicate_plan)}",
        "",
        "## Classes",
        "",
    ]
    val_share = table.groupby("class_label")["split"].apply(lambda s: (s == "val").mean())
    rows = table.groupby("class_label").size().sort_values(ascending=False, kind="stable")
    off_pool_classes = set(off_pool["class_label"])
    for class_label, count in rows.items():
        marker = " (off-pool)" if class_label in off_pool_classes else ""
        lines.append(
            f"- {class_label}: {count} rows, {objects_per_class[class_label]} objects, "
            f"val {val_share[class_label]:.0%}{marker}"
        )
    return "\n".join(lines) + "\n"
