"""Save and load self-describing checkpoints.

A checkpoint's `config` holds the model name, task and label space, so the file alone rebuilds
the model. The keys match the notebook's `M2_patched_*` files, which load the same way. Files
are read with `weights_only=True`, so loading one cannot run code hidden in it.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from object_search.data.label_space import LabelSpace
from object_search.models.factory import create_model


class CheckpointError(ValueError):
    """The file is not a checkpoint this package can use."""


def label_config(space: LabelSpace) -> dict[str, Any]:
    return {
        "n_classes": len(space.class_names),
        "class_names": list(space.class_names),
        "attr_schema": {group: list(values) for group, values in space.attributes.items()},
    }


def label_space_of(config: Mapping[str, Any]) -> LabelSpace:
    return LabelSpace(
        tuple(config["class_names"]),
        {group: tuple(values) for group, values in config["attr_schema"].items()},
    )


def save_file(path: Path, payload: Mapping[str, Any]) -> None:
    """Write through a temporary file, so an interrupted save never leaves a broken one."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    torch.save(dict(payload), partial)
    os.replace(partial, path)


def read_file(path: Path) -> dict[str, Any]:
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def load_model(path: Path, expected_sha256: str | None = None) -> tuple[Any, dict[str, Any]]:
    """The model in eval mode on the CPU, and the checkpoint's contents."""
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise CheckpointError(f"{path} does not match its recorded SHA-256")
    checkpoint = read_file(path)
    missing = {"state_dict", "config"} - set(checkpoint)
    if missing:
        raise CheckpointError(f"{path} is missing {sorted(missing)}")
    config = checkpoint["config"]
    model = create_model(
        config["model_name"], config["task"], label_space_of(config), pretrained=False
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
