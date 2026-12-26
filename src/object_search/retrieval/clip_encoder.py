"""CLIP ViT-B/16 text and image vectors for free-text search.

The towers and their projection layers are called directly instead of `get_image_features` /
`get_text_features`: those helpers changed their return type across transformers versions, and
that change produced the invalid 0.0 benchmark. The weights are pinned to one Hugging Face
revision, converted once to safetensors under artifacts/weights/, and loaded offline.
torch and transformers are imported only inside the functions that need them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from PIL.Image import Image

CLIP_REPO = "openai/clip-vit-base-patch16"
# `main` on 23 Nov 2026 (last changed 2022-10-04). It ships only pytorch_model.bin.
CLIP_REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
DEFAULT_WEIGHTS_DIR = Path("artifacts") / "weights" / f"clip-vit-base-patch16@{CLIP_REVISION[:12]}"
DOWNLOAD_PATTERNS = ("*.json", "*.txt", "pytorch_model.bin")
SAFETENSORS_FILE = "model.safetensors"
DEFAULT_BATCH_SIZE = 64


class ClipEncoder:
    """Turns photos and texts into unit-length vectors in CLIP's shared space."""

    def __init__(
        self,
        model: Any,
        preprocess_images: Callable[[Sequence[Image]], Any],
        tokenize: Callable[[Sequence[str]], Mapping[str, Any]],
        device: str = "cpu",
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._model = model
        self._preprocess_images = preprocess_images
        self._tokenize = tokenize
        self._device = device
        self._batch_size = batch_size
        self.dim = int(model.config.projection_dim)

    def encode_images(self, images: Sequence[Image]) -> np.ndarray:
        def embed(batch: Sequence[Image]) -> Any:
            pixels = self._preprocess_images(batch).to(self._device)
            pooled = self._model.vision_model(pixel_values=pixels).pooler_output
            return self._model.visual_projection(pooled)

        return self._encode(images, embed)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        def embed(batch: Sequence[str]) -> Any:
            tokens = {k: v.to(self._device) for k, v in self._tokenize(batch).items()}
            pooled = self._model.text_model(
                input_ids=tokens["input_ids"], attention_mask=tokens.get("attention_mask")
            ).pooler_output
            return self._model.text_projection(pooled)

        return self._encode(texts, embed)

    def _encode(self, items: Sequence[Any], embed: Callable[[Sequence[Any]], Any]) -> np.ndarray:
        import torch

        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        chunks = []
        with torch.no_grad():
            for start in range(0, len(items), self._batch_size):
                vectors = embed(items[start : start + self._batch_size])
                chunks.append(torch.nn.functional.normalize(vectors, dim=-1).float().cpu())
        return torch.cat(chunks).numpy()


def verify_weights(weights_dir: Path) -> None:
    """Refuse weights that are missing or differ from the SHA-256 recorded when prepared."""
    weights = weights_dir / SAFETENSORS_FILE
    if not weights.is_file():
        raise FileNotFoundError(
            f"no CLIP weights in {weights_dir}; run "
            "`python -c 'from object_search.retrieval.clip_encoder import prepare_weights; "
            "prepare_weights()'` once"
        )
    manifest = weights_dir / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} is missing; rerun prepare_weights()")
    expected = json.loads(manifest.read_text())["safetensors_sha256"]
    if _sha256(weights) != expected:
        raise ValueError(f"{weights} does not match the SHA-256 in {manifest}")


def load_clip(weights_dir: Path = DEFAULT_WEIGHTS_DIR, device: str = "cpu") -> ClipEncoder:
    """Load the pinned CLIP from verified local safetensors only; never downloads."""
    verify_weights(weights_dir)
    from transformers import CLIPModel, CLIPProcessor
    from transformers.utils import logging

    logging.disable_progress_bar()
    model = CLIPModel.from_pretrained(weights_dir, use_safetensors=True, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(weights_dir, local_files_only=True)

    def preprocess(images: Sequence[Image]) -> Any:
        rgb = [image.convert("RGB") for image in images]
        return processor(images=rgb, return_tensors="pt")["pixel_values"]

    def tokenize(texts: Sequence[str]) -> Mapping[str, Any]:
        encoded = processor(text=list(texts), return_tensors="pt", padding=True, truncation=True)
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}

    return ClipEncoder(model.to(device).eval(), preprocess, tokenize, device=device)


def prepare_weights(
    weights_dir: Path = DEFAULT_WEIGHTS_DIR, revision: str = CLIP_REVISION
) -> dict[str, str]:
    """Download the pinned revision once and store it as safetensors with a manifest."""
    from huggingface_hub import snapshot_download
    from transformers import CLIPModel, CLIPProcessor

    snapshot = Path(
        snapshot_download(CLIP_REPO, revision=revision, allow_patterns=list(DOWNLOAD_PATTERNS))
    )
    # transformers reads pytorch_model.bin with torch.load(weights_only=True)
    CLIPModel.from_pretrained(snapshot).save_pretrained(weights_dir)
    CLIPProcessor.from_pretrained(snapshot).save_pretrained(weights_dir)
    manifest = {
        "repo": CLIP_REPO,
        "revision": revision,
        "source_sha256": _sha256(snapshot / "pytorch_model.bin"),
        "safetensors_sha256": _sha256(weights_dir / SAFETENSORS_FILE),
    }
    (weights_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
