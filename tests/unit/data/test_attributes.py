"""Tests for attribute normalization."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from object_search.data.attributes import (
    attribute_vocabulary,
    clean_attribute_string,
    normalize_attributes,
    normalize_value,
    vocabulary_yaml,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" Grey ", "gray"),
        ('"Multi-Colored"', "multicolor"),
        ("red+blue", "blue_and_red"),
        ("Metal and Plastic", "metal_and_plastic"),
        ("", "unknown"),
    ],
)
def test_normalize_value(raw: str, expected: str) -> None:
    assert normalize_value(raw) == expected


def test_fixes_key_typos_and_fills_every_key() -> None:
    assert clean_attribute_string("colour:Grey;matrial:platic") == (
        "color:gray;material:plastic;condition:unknown;size:unknown",
        "",
    )


def test_moves_a_color_written_as_material_to_color() -> None:
    attributes, _ = clean_attribute_string("material:black;condition:new")

    assert attributes == "color:black;material:unknown;condition:new;size:unknown"


def test_keeps_the_first_value_and_parks_conflicts_and_unknown_keys() -> None:
    attributes, extra = clean_attribute_string("color:red, color:blue; shape:round; shiny; unknown")

    assert attributes == "color:red;material:unknown;condition:unknown;size:unknown"
    assert extra == "color:blue;shape:round;shiny"


def test_a_missing_cell_becomes_an_extra_nan_tag_like_the_original_script() -> None:
    assert clean_attribute_string(math.nan) == (
        "color:unknown;material:unknown;condition:unknown;size:unknown",
        "nan",
    )


def test_normalize_attributes_adds_extra_column_without_touching_input() -> None:
    table = pd.DataFrame({"attributes": ["color:red;shiny"]})

    out = normalize_attributes(table)

    assert out.loc[0, "extra_attributes"] == "shiny"
    assert table.loc[0, "attributes"] == "color:red;shiny"


def test_vocabulary_sorts_values_and_puts_unknown_last() -> None:
    vocabulary = attribute_vocabulary(
        ["color:red;material:unknown;condition:new;size:small", "color:blue;size:unknown"]
    )

    assert vocabulary["color"] == ("blue", "red", "unknown")
    assert vocabulary["material"] == ("unknown",)
    assert vocabulary_yaml(vocabulary).splitlines()[0] == "color: [blue, red, unknown]"
