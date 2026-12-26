"""Turn a short text such as "blue plastic bottles" into a class, a color and a material.

Only words the models know can be found: class names, the teams' own words for a class (`mug` for
`tableware_cup`), and the attribute values with their merged spellings (`navy`, `cloth`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from object_search.data.captions import object_name

FILTERS = ("color", "material")
# Everyday words that no team used as a label or a merged value.
EXTRA_WORDS = {
    "color": {
        "grey": "gray", "clear": "transparent", "navy": "blue", "golden": "gold",
        "multicolored": "multicolor", "multicoloured": "multicolor", "colorful": "multicolor",
    },
    "material": {"wooden": "wood", "steel": "metal", "metallic": "metal", "cloth": "fabric"},
}  # fmt: skip


@dataclass(frozen=True)
class Query:
    text: str
    class_labels: tuple[str, ...] = ()  # more than one for a general word, e.g. "bottle"
    color: str | None = None
    material: str | None = None


@dataclass(frozen=True)
class Vocabulary:
    classes: Mapping[str, tuple[str, ...]]  # phrase -> class labels
    values: Mapping[str, Mapping[str, str]]  # group -> word -> value

    def parse(self, text: str) -> Query:
        words = _words(text)
        found: dict[str, str] = {}
        rest = list(words)
        # The object usually comes last, so read it first: "soap bar" is an object, not a material.
        labels, start, end = self._find_class(words)
        rest[start:end] = [""] * (end - start)
        for group in FILTERS:
            for word in rest:
                if word in self.values.get(group, {}):
                    found.setdefault(group, self.values[group][word])
        return Query(text, labels, found.get("color"), found.get("material"))

    def _find_class(self, words: Sequence[str]) -> tuple[tuple[str, ...], int, int]:
        """The longest known phrase, the last one on a tie, and where it is in `words`."""
        for length in range(len(words), 0, -1):
            for start in range(len(words) - length, -1, -1):
                labels = self.classes.get(" ".join(words[start : start + length]))
                if labels:
                    return labels, start, start + length
        return (), 0, 0


def build_vocabulary(
    class_names: Sequence[str],
    attribute_values: Mapping[str, Sequence[str]],
    class_words: Iterable[tuple[str, str]] = (),
    value_words: Iterable[tuple[str, str, str]] = (),
) -> Vocabulary:
    """`class_words` are (word, class label); `value_words` are (group, word, value).

    Words for a class or value the models do not predict are left out.
    """
    known = set(class_names)
    names = {_phrase(object_name(label)): (label,) for label in class_names}
    general: dict[str, set[str]] = {}
    for label in class_names:  # "bottle" means every kind of bottle
        general.setdefault(_words(object_name(label))[-1], set()).add(label)
    classes = {word: tuple(sorted(labels)) for word, labels in general.items()}
    other: dict[str, set[str]] = {}
    for word, label in class_words:
        if label in known:
            other.setdefault(_phrase(word), set()).add(label)
    for word, labels in other.items():
        if len(labels) == 1:
            classes.setdefault(word, tuple(labels))
    values = {}
    for group in FILTERS:
        allowed = set(attribute_values.get(group, ()))
        merged = [(w, v) for g, w, v in value_words if g == group]
        pairs = [*EXTRA_WORDS[group].items(), *merged, *((v, v) for v in allowed)]
        values[group] = {word: value for word, value in pairs if value in allowed}
    return Vocabulary({**classes, **names}, values)


def _phrase(text: str) -> str:
    return " ".join(_words(text))


def _words(text: str) -> list[str]:
    """Lowercase words without a plural ending, the same way for queries and names."""
    return [_singular(word) for word in re.findall(r"[a-z0-9]+", text.lower())]


def _singular(word: str) -> str:
    if len(word) <= 3 or word.endswith("ss"):
        return word
    if word.endswith(("shes", "ches", "xes", "sses")):
        return word[:-2]
    return word.removesuffix("s")
