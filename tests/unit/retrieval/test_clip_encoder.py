"""Tests for the CLIP encoder with a tiny random model (needs the `ml` extra; skipped in CI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from PIL import Image  # noqa: E402

from object_search.retrieval.clip_encoder import ClipEncoder, load_clip  # noqa: E402

IMAGE_SIZE = 32
PROJECTION = 16


def tiny_encoder(batch_size: int = 2) -> ClipEncoder:
    torch.manual_seed(0)
    config = transformers.CLIPConfig(
        text_config={"vocab_size": 50, "hidden_size": 32, "intermediate_size": 64,
                     "num_hidden_layers": 1, "num_attention_heads": 2,
                     "max_position_embeddings": 16},
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "image_size": IMAGE_SIZE, "patch_size": 8},
        projection_dim=PROJECTION,
    )  # fmt: skip
    model = transformers.CLIPModel(config).eval()

    def preprocess(images: list[Image.Image]) -> object:
        arrays = [np.asarray(im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))) for im in images]
        return torch.tensor(np.stack(arrays), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

    def tokenize(texts: list[str]) -> dict[str, object]:
        ids = torch.tensor([[1 + len(t) % 40, 2, 3] for t in texts])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    return ClipEncoder(model, preprocess, tokenize, batch_size=batch_size)


def photos(n: int) -> list[Image.Image]:
    return [Image.new("RGB", (96, 96), color=(40 * i, 255 - 40 * i, 128)) for i in range(n)]


def test_image_and_text_vectors_are_unit_length_in_one_shared_space() -> None:
    encoder = tiny_encoder()

    images = encoder.encode_images(photos(3))  # 3 photos across two batches of 2
    texts = encoder.encode_texts(["a photo of a mug", "a keyboard"])

    assert images.shape == (3, PROJECTION)
    assert texts.shape == (2, PROJECTION)
    assert np.allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(texts, axis=1), 1.0, atol=1e-5)


def test_batching_does_not_change_the_vectors() -> None:
    assert np.allclose(
        tiny_encoder(batch_size=1).encode_images(photos(3)),
        tiny_encoder(batch_size=64).encode_images(photos(3)),
        atol=1e-5,
    )


def test_empty_input_gives_an_empty_matrix() -> None:
    assert tiny_encoder().encode_texts([]).shape == (0, PROJECTION)


def test_load_clip_refuses_to_download(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no CLIP weights"):
        load_clip(tmp_path)
