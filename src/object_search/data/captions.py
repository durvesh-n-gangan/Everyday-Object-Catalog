"""Fill missing captions from the attributes and the object's name."""

from __future__ import annotations

import pandas as pd

DOMAIN_PREFIXES = (
    "small_appliances_", "home_storage_", "food_storage_", "personal_care_", "electronics_",
    "stationery_", "tableware_", "clothing_", "footwear_", "travel_", "kitchen_", "sports_",
    "medical_", "cosmetics_", "arts_", "tools_", "bathroom_", "furniture_", "cleaning_",
)  # fmt: skip
MIN_CAPTION_WORDS = 5


def object_name(class_label: str) -> str:
    """`tableware_water_bottle` -> `water bottle`."""
    for prefix in DOMAIN_PREFIXES:
        if class_label.startswith(prefix):
            return class_label[len(prefix) :].replace("_", " ")
    return class_label.replace("_", " ")


def synthesize_caption(attributes: str, class_label: str) -> str:
    values = dict(pair.split(":") for pair in attributes.split(";") if pair)
    words = [
        values[key]
        for key in ("condition", "size", "color", "material")
        if values.get(key, "unknown") != "unknown"
    ]
    words.append(object_name(class_label))
    caption = " ".join(words).replace("_", " ")
    if len(caption.split()) < MIN_CAPTION_WORDS:
        caption += " on a plain background"
    return caption


def fill_captions(table: pd.DataFrame) -> pd.DataFrame:
    """Keep every original caption; synthesize the missing ones and mark their source."""
    out = table.copy()
    missing = out["caption"].isna() | (out["caption"].astype(str).str.strip() == "")
    out["caption_source"] = "original"
    out.loc[missing, "caption"] = [
        synthesize_caption(a, c)
        for a, c in zip(
            out.loc[missing, "attributes"], out.loc[missing, "class_label"], strict=True
        )
    ]
    out.loc[missing, "caption_source"] = "derived"
    out["caption"] = out["caption"].astype(str).str.strip()
    return out
