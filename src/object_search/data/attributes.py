"""Normalize attribute strings to exactly four keys: color, material, condition, size."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from types import MappingProxyType

import pandas as pd

SCHEMA_KEYS = ("color", "material", "condition", "size")
KEY_MAP = MappingProxyType({"colour": "color", "conidition": "condition", "matrial": "material"})
VALUE_MAP = MappingProxyType(
    {
        "biege": "beige",
        "grey": "gray",
        "golden": "gold",
        "clear": "transparent",
        "multi-color": "multicolor",
        "multi-colored": "multicolor",
        "multi_color": "multicolor",
        "multi-colour": "multicolor",
        "multi_colour": "multicolor",
        "platic": "plastic",
        "wooden": "wood",
        "nan": "unknown",
        "none": "unknown",
    }
)
# Colors that some teams wrote under `material`; they are moved to `color`.
COLOR_WORDS = frozenset(
    {
        "black", "white", "blue", "red", "green", "silver", "gray", "pink", "yellow",
        "purple", "orange", "brown", "gold", "beige", "maroon", "teal", "multicolor",
    }
)  # fmt: skip


def normalize_value(value: str) -> str:
    text = value.strip().strip('"').strip().lower().replace(" ", "_")
    text = VALUE_MAP.get(text, text)
    if "+" in text or "_and_" in text:  # compound values: one separator, sorted parts
        parts = sorted(VALUE_MAP.get(p, p) for p in re.split(r"\+|_and_", text) if p)
        text = "_and_".join(parts)
    return text or "unknown"


def clean_attribute_string(raw: object) -> tuple[str, str]:
    """Return (`color:..;material:..;condition:..;size:..`, extra tags that fit no key)."""
    core: dict[str, str] = {}
    extra: list[str] = []
    for item in re.split(r"[;,]", str(raw)):
        item = item.strip().strip('"').strip()
        if not item:
            continue
        if ":" not in item:
            token = item.lower().replace(" ", "_")
            if token != "unknown":  # a bare 'unknown' carries no information
                extra.append(token)
            continue
        key, value = item.split(":", 1)
        key = key.strip().strip('"').strip().lower()
        key = KEY_MAP.get(key, key)
        value = normalize_value(value)
        if key not in SCHEMA_KEYS:
            extra.append(f"{key}:{value}")
            continue
        core.setdefault(key, value)  # the first value wins
        if core[key] != value:
            extra.append(f"{key}:{value}")
    if core.get("material") in COLOR_WORDS:
        core.setdefault("color", core["material"])
        core["material"] = "unknown"
    attributes = ";".join(f"{key}:{core.get(key, 'unknown')}" for key in SCHEMA_KEYS)
    return attributes, ";".join(extra)


def normalize_attributes(table: pd.DataFrame) -> pd.DataFrame:
    cleaned = [clean_attribute_string(raw) for raw in table["attributes"]]
    out = table.copy()
    out["attributes"] = [attributes for attributes, _ in cleaned]
    out["extra_attributes"] = [extra for _, extra in cleaned]
    return out


def attribute_vocabulary(attribute_strings: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Every value seen per key, sorted, with `unknown` last."""
    counts: dict[str, Counter[str]] = {key: Counter() for key in SCHEMA_KEYS}
    for text in attribute_strings:
        for pair in text.split(";"):
            if pair:
                key, value = pair.split(":")
                counts[key][value] += 1
    return {
        key: (*sorted(v for v in counts[key] if v != "unknown"), "unknown") for key in SCHEMA_KEYS
    }


def vocabulary_yaml(vocabulary: dict[str, tuple[str, ...]]) -> str:
    return "".join(f"{key}: [{', '.join(values)}]\n" for key, values in vocabulary.items())
