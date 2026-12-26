"""A small search index made by hand, so that search can be tested without deep learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from object_search.data.label_space import load_table
from object_search.retrieval.index import PHOTO_COLUMNS, SearchIndex, make_index, save_index
from training_fixtures import CLASSES


class StubClip:
    """Puts photos and texts in a two-number space: how red, and how green."""

    def encode_images(self, photos: list[Image.Image]) -> np.ndarray:
        colors = np.array([photo.getpixel((20, 20))[:2] for photo in photos], dtype=float) + 1
        return colors / np.linalg.norm(colors, axis=1, keepdims=True)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] if "ruby" in text else [0.0, 1.0] for text in texts])


def write_index(root: Path, directory: Path, clip: bool = True) -> SearchIndex:
    """The validation photos of `write_training_repo`, as seen by a model that is always right."""
    table = load_table(root, "v1")
    pool = table.loc[table["split"] == "val", list(PHOTO_COLUMNS)].reset_index(drop=True)
    names, colors = sorted(CLASSES), sorted(CLASSES.values())
    truth = [CLASSES[label] for label in pool["class_label"]]
    photos = [Image.open(root / path).convert("RGB") for path in pool["image_path"]]
    manifest = {
        "dataset_version": "v1",
        "split": "val",
        "class_names": names,
        "attribute_values": {"color": colors},
        "class_words": [("pitcher", "kitchen_jug")],
        "value_words": [("color", "crimson", "red")],
    }
    index = make_index(
        pool,
        0.7 * np.equal.outer(list(pool["class_label"]), names) + 0.1,
        {"color": 0.7 * np.equal.outer(truth, colors) + 0.1},
        StubClip().encode_images(photos) if clip else None,
        manifest,
    )
    save_index(index, directory)
    return index
