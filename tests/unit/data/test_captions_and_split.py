"""Tests for caption filling and the v1 train/val split."""

from __future__ import annotations

import math

import pandas as pd

from object_search.data.captions import fill_captions, object_name, synthesize_caption
from object_search.data.split import split_v1


def test_object_name_drops_the_domain_prefix() -> None:
    assert object_name("tableware_water_bottle") == "water bottle"
    assert object_name("mystery_thing") == "mystery thing"


def test_synthesized_captions_use_known_attributes_and_reach_five_words() -> None:
    full = "color:blue;material:plastic;condition:new;size:small"
    sparse = "color:unknown;material:unknown;condition:unknown;size:unknown"

    assert (
        synthesize_caption(full, "tableware_water_bottle") == "new small blue plastic water bottle"
    )
    assert synthesize_caption(sparse, "tableware_mug") == "mug on a plain background"


def test_fill_captions_keeps_originals_and_marks_derived_ones() -> None:
    table = pd.DataFrame(
        {
            "caption": [" a red mug on a desk ", math.nan, "  "],
            "attributes": ["color:red;material:ceramic;condition:new;size:small"] * 3,
            "class_label": ["tableware_mug"] * 3,
        }
    )

    out = fill_captions(table)

    assert list(out["caption_source"]) == ["original", "derived", "derived"]
    assert out.loc[0, "caption"] == "a red mug on a desk"
    assert out.loc[1, "caption"] == "new small red ceramic mug"


def objects(class_label: str, sizes: list[int]) -> list[dict[str, str]]:
    return [
        {"class_label": class_label, "instance_id": f"{class_label}_{i}"}
        for i, size in enumerate(sizes)
        for _ in range(size)
    ]


def test_split_keeps_every_object_on_one_side_and_aims_for_twenty_percent() -> None:
    table = pd.DataFrame(
        objects("mug", [5] * 10) + objects("pen", [4, 4, 4]) + objects("solo", [5])
    )

    split, singles = split_v1(table)

    per_object = split.groupby(table["instance_id"]).nunique()
    assert (per_object == 1).all()
    assert singles == ("solo",)
    assert set(split[table["class_label"] == "solo"]) == {"train"}
    assert (split[table["class_label"] == "mug"] == "val").sum() == 10
    assert set(split[table["class_label"] == "pen"]) == {"train", "val"}


def test_split_is_deterministic_for_a_seed() -> None:
    table = pd.DataFrame(objects("mug", [5, 3, 4, 6, 2, 5, 5, 1]))

    assert split_v1(table)[0].equals(split_v1(table)[0])


def test_split_never_puts_every_object_in_val() -> None:
    table = pd.DataFrame(objects("tiny", [1, 1]))

    split, _ = split_v1(table, val_share=0.9)

    assert set(split) == {"train", "val"}
