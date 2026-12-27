"""A tiny cleaned dataset that a tiny model can train on in seconds."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from PIL import Image

from helpers import REFERENCE_HEADERS, write_files
from object_search.domain.records import COLUMNS

CLASSES = {"kitchen_jug": "red", "tableware_cup": "green", "tableware_mug": "blue"}
TINY_MODEL = "test_resnet"

RECIPE = {
    "recipe": "baseline",
    "model_name": TINY_MODEL,
    "input_size": 32,
    "batch_size": 4,
    "max_epochs": 3,
    "patience": 3,
    "head_lr": 1e-2,
    "backbone_lr": 1e-3,
    "weight_decay": 0.01,
    "label_smoothing": 0.1,
    "attribute_smoothing": 0.0,
    "class_weight_power": 0.0,
    "logit_adjustment": 0.0,
    "clip_norm": 1.0,
    "augment": "light",
    "layer_decay": 1.0,
    "ema_decay": 0.0,
}
MODERN = {
    **RECIPE,
    "recipe": "modern",
    "augment": "strong",
    "layer_decay": 0.5,
    "ema_decay": 0.9,
}
WEIGHTED = {**MODERN, "recipe": "weighted", "class_weight_power": 0.5}
ADJUSTED = {**MODERN, "recipe": "adjusted", "logit_adjustment": 0.5}
SMOOTH = {**MODERN, "recipe": "smooth", "attribute_smoothing": 0.1}


def training_table(photos_per_object: int = 3) -> pd.DataFrame:
    """Per class and team: two train objects and one val object. Color matches the class."""
    rows = [
        {
            "image_path": f"images/Team{team}_{label}_{obj}_{shot}.png",
            "class_label": label,
            "attributes": f"color:{color};material:unknown;condition:unknown;size:unknown",
            "caption": f"a {color} object",
            "split": "val" if obj == 3 else "train",
            "instance_id": f"Team{team}_{label}_{obj}",
            "extra_attributes": "",
            "off_pool": False,
            "needs_review": False,
            "caption_source": "original",
            "instance_id_source": "derived_block5",
            "original_image_id": None,
            "raw_class_label": label,
        }
        for team in (2, 16)
        for label, color in CLASSES.items()
        for obj in (1, 2, 3)
        for shot in range(photos_per_object)
    ]
    return pd.DataFrame(rows, columns=list(COLUMNS))


def write_training_repo(root: Path) -> Path:
    """`training_table` as dataset version v1, with its photos and one excluded photo."""
    table = training_table()
    table.loc[0, "needs_review"] = True  # cleaning flags every excluded photo
    photos = {}
    for path, label in zip(table["image_path"], table["class_label"], strict=True):
        buffer = io.BytesIO()
        photo = Image.new("RGB", (24, 24), CLASSES[label])
        photo.paste("white", (2, 3, 9, 14))  # off-center, so random crops and flips change it
        photo.save(buffer, format="PNG")
        photos[path] = buffer.getvalue()
    excluded = f"{table['image_path'][0]},mislabeled\n"
    recipe = "".join(
        f'{name} = "{value}"\n' if isinstance(value, str) else f"{name} = {value}\n"
        for name, value in RECIPE.items()
    )
    texts = {
        "data/processed/v1/clean.csv": table.to_csv(index=False),
        "data/reference/excluded_images.csv": REFERENCE_HEADERS["excluded_images.csv"] + excluded,
        "recipe.toml": recipe,
    }
    write_files(root, {**photos, **{name: text.encode() for name, text in texts.items()}})
    return root
