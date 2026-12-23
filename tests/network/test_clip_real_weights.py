"""Sanity check of the real, pinned CLIP weights on Team16 photos (downloads ~600 MB once).

This is the first evidence that the explicit-tower encoder works under the locked
transformers version. It is not a benchmark score; S11 measures retrieval properly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from PIL import Image  # noqa: E402

from object_search.retrieval.clip_encoder import (  # noqa: E402
    DEFAULT_WEIGHTS_DIR,
    SAFETENSORS_FILE,
    load_clip,
    prepare_weights,
)

pytestmark = [pytest.mark.network, pytest.mark.data]

TEXTS = ["a photo of a mug", "a photo of a keyboard", "a photo of a backpack"]
CASES = [
    ("images/Team16_mug3.jpg", 0),
    ("images/Team16_keyboard1.jpg", 1),
    ("images/Team16_backpack1.jpg", 2),
]


@pytest.mark.parametrize(("image_path", "expected"), CASES)
def test_real_clip_matches_team16_photos_to_their_object(
    image_path: str, expected: int, repo_root: Path
) -> None:
    weights = repo_root / DEFAULT_WEIGHTS_DIR
    if not (weights / SAFETENSORS_FILE).is_file():
        prepare_weights(weights)
    encoder = load_clip(weights)

    with Image.open(repo_root / image_path) as photo:
        image_vector = encoder.encode_images([photo])[0]
    scores = encoder.encode_texts(TEXTS) @ image_vector

    assert int(np.argmax(scores)) == expected, dict(zip(TEXTS, scores.round(3), strict=True))
