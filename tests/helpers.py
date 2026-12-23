"""Helpers shared by test modules (importable because pytest puts tests/ on the path)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd

MakeGitRepo = Callable[..., Path]


def write_files(root: Path, files: Mapping[str, bytes]) -> None:
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


REFERENCE_HEADERS = {
    "class_mapping.csv": "raw_class_label,class_label,off_pool,needs_review,basis\n",
    "image_class_overrides.csv": (
        "image_path,raw_class_label,class_label,off_pool,needs_review,note\n"
    ),
    "excluded_images.csv": "image_path,reason\n",
}


def write_mini_dataset(
    root: Path,
    rows: Sequence[Mapping[str, object]],
    images: Mapping[str, bytes],
    reference: Mapping[str, str] | None = None,
) -> Path:
    """Write Dataset.xlsx, photos and data/reference/ tables for a tiny cleaning run."""
    pd.DataFrame(list(rows)).to_excel(root / "Dataset.xlsx", index=False)
    write_files(root, images)
    reference_dir = root / "data" / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    for name, header in REFERENCE_HEADERS.items():
        (reference_dir / name).write_text(header + (reference or {}).get(name, ""))
    return root
