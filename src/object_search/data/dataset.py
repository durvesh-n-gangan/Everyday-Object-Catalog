"""Photos and targets for training and evaluation.

torch is imported only inside the functions that need it.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from object_search.data.label_space import LabelSpace

TASKS = ("classification", "attributes")


class PhotoDataset:
    """Map-style dataset. Photos are 96 px, so all are decoded once into memory (~330 MB for D2).

    A missing or broken photo raises here, before any training starts.
    """

    def __init__(
        self,
        table: pd.DataFrame,
        root: Path,
        task: str,
        space: LabelSpace,
        transform: Callable[[Image.Image], Any],
    ) -> None:
        import torch

        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        if table.empty:
            raise ValueError("no photos to load")
        targets = (
            space.class_targets(list(table["class_label"]))
            if task == "classification"
            else [space.attribute_targets(value) for value in table["attributes"]]
        )
        self._targets = torch.tensor(targets, dtype=torch.long)
        self._transform = transform
        self._photos = [_decode(root / path) for path in table["image_path"]]

    def __len__(self) -> int:
        return len(self._photos)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        return self._transform(self._photos[index]), self._targets[index]


def make_loader(
    dataset: PhotoDataset, batch_size: int, generator: Any = None, pin_memory: bool = False
) -> Any:
    """Batches in table order, or shuffled when a `generator` is given.

    No worker processes: the photos are already in memory, and copying them would cost more.
    """
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=generator is not None,
        generator=generator,
        num_workers=0,
        pin_memory=pin_memory,
    )


def _decode(path: Path) -> Image.Image:
    with Image.open(path) as photo:
        return photo.convert("RGB")
