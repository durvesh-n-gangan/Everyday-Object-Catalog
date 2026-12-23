"""Small tables and photos shared by the object-review tests."""

from __future__ import annotations

import io

import pandas as pd
from PIL import Image

from object_search.domain.records import COLUMNS

OVERRIDE_HEADER = ["image_path", "object", "reviewer", "reviewed_on", "note"]
THREE_MUGS = {n: ("blue-diamond", "steel", "yellow")[(n - 1) % 3] for n in range(1, 16)}


def jpeg(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (96, 96), (shade, 100, 200)).save(buffer, format="JPEG")
    return buffer.getvalue()


def v1_table(team: str = "16", photos: int = 15) -> pd.DataFrame:
    """One mug class: `photos` photos in blocks of 5, all in train."""
    rows = [
        {
            "image_path": f"images/Team{team}_mug{n}.jpg",
            "class_label": "tableware_mug",
            "attributes": "color:unknown;material:unknown;condition:unknown;size:unknown",
            "caption": "a mug on a table top",
            "split": "train",
            "instance_id": f"Team{team}_tableware_mug_{(n - 1) // 5 + 1:02d}",
            "extra_attributes": "",
            "off_pool": False,
            "needs_review": False,
            "caption_source": "original",
            "instance_id_source": "derived_block5",
            "original_image_id": f"MUG{n}",
            "raw_class_label": "mug",
        }
        for n in range(1, photos + 1)
    ]
    return pd.DataFrame(rows, columns=list(COLUMNS))


def overrides_for(table: pd.DataFrame, objects: dict[int, str]) -> pd.DataFrame:
    """Review Team16 mug photos: photo number -> object name."""
    rows = [
        (f"images/Team16_mug{n}.jpg", name, "Durvesh", "2026-11-23", "")
        for n, name in objects.items()
    ]
    return pd.DataFrame(rows, columns=OVERRIDE_HEADER)
