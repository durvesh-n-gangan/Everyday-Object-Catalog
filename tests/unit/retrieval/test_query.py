"""Tests for reading a search text."""

from __future__ import annotations

from pathlib import Path

import pytest

from object_search.data.label_space import build_label_space, load_table
from object_search.retrieval.index import other_words
from object_search.retrieval.query import Vocabulary, build_vocabulary

CLASSES = (
    "personal_care_soap_bar",
    "stationery_scissors",
    "stationery_eraser",
    "tableware_cup",
    "tableware_water_bottle",
    "personal_care_shampoo_bottle",
)
VALUES = {"color": ("blue", "gray", "green"), "material": ("metal", "plastic", "rubber", "soap")}


@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    class_words = [("mug", "tableware_cup"), ("rubber", "stationery_eraser"), ("hat", "gone")]
    value_words = [("color", "teal", "green"), ("material", "steel", "metal")]
    return build_vocabulary(CLASSES, VALUES, class_words, value_words)


@pytest.mark.parametrize(
    ("text", "labels", "color", "material"),
    [
        ("blue plastic water bottles", ["tableware_water_bottle"], "blue", "plastic"),
        ("a photo of a teal steel MUG!", ["tableware_cup"], "green", "metal"),
        ("bottle", ["personal_care_shampoo_bottle", "tableware_water_bottle"], None, None),
        ("soap bar", ["personal_care_soap_bar"], None, None),  # its "soap" is not a material
        ("blue rubber", ["stationery_eraser"], "blue", None),
        ("rubber cup", ["tableware_cup"], None, "rubber"),  # the object usually comes last
        ("scissors", ["stationery_scissors"], None, None),
        ("something grey", [], "gray", None),
        ("a red hat", [], None, None),  # neither word is one the models can predict
        ("", [], None, None),
    ],
)
def test_words_become_a_class_a_color_and_a_material(
    vocabulary: Vocabulary, text: str, labels: list[str], color: str | None, material: str | None
) -> None:
    query = vocabulary.parse(text)

    assert sorted(query.class_labels) == labels
    assert (query.color, query.material) == (color, material)


@pytest.mark.data
def test_every_v2_class_and_the_teams_own_words_are_understood(repo_root: Path) -> None:
    space = build_label_space(load_table(repo_root, "v2"))
    words = other_words(repo_root, "v2")
    vocabulary = build_vocabulary(
        space.class_names, space.attributes, words["class_words"], words["value_words"]
    )

    from object_search.data.captions import object_name

    for label in space.class_names:
        assert vocabulary.parse(f"a photo of a blue plastic {object_name(label)}").class_labels == (
            label,
        )
    mug = vocabulary.parse("navy ceramic mug")
    assert (mug.class_labels, mug.color, mug.material) == (("tableware_cup",), "blue", "ceramic")
    assert vocabulary.parse("maroon sneakers").color == "red"
    assert vocabulary.parse("maroon sneakers").class_labels == ("footwear_shoes",)
