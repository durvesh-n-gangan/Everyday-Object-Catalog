"""Search the indexed photos and describe a new photo: what the commands and the demo page use."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from object_search.data.captions import object_name
from object_search.retrieval.index import SearchIndex, load_index
from object_search.retrieval.query import Query
from object_search.retrieval.scorer import top_k

TRAINING_PHOTO_SIZE = 96  # every dataset photo is 96 x 96, so new photos are shrunk to match
MAX_PHOTO_PIXELS = 50_000_000
TOP_CLASSES = 3
REMEMBERED_TEXTS = 256


class PhotoTooLargeError(ValueError):
    """The photo has more pixels than this project opens."""


@dataclass(frozen=True)
class Hit:
    row: int  # the photo's row in the index
    image_path: str
    caption: str
    class_label: str
    score: float


@dataclass(frozen=True)
class SearchAnswer:
    query: Query
    method: str  # "labels" when an object was recognized in the text, else "clip"
    hits: tuple[Hit, ...]

    @property
    def explanation(self) -> str:
        if self.method == "clip":
            return "No known object in the text, so CLIP compared the whole sentence."
        names = " or ".join(object_name(label) for label in self.query.class_labels)
        words = [word for word in (self.query.color, self.query.material) if word]
        return f"Looking for: {' '.join([*words, names])}"


@dataclass(frozen=True)
class Prediction:
    classes: tuple[tuple[str, float], ...]  # the best guesses with their probabilities
    attributes: Mapping[str, tuple[str, float]]


class Catalog:
    """An index, with the models it was built from when their checkpoints are given."""

    def __init__(
        self,
        index: SearchIndex,
        class_model: tuple[Any, Mapping[str, Any]] | None = None,
        attribute_model: tuple[Any, Mapping[str, Any]] | None = None,
        clip: Any = None,
    ) -> None:
        self.index = index
        self._class_model = class_model
        self._attribute_model = attribute_model
        self._clip = clip
        self._text_vector = lru_cache(REMEMBERED_TEXTS)(self._encode_text)

    @property
    def has_clip(self) -> bool:
        return self._clip is not None

    def _encode_text(self, text: str) -> np.ndarray:
        return self._clip.encode_texts([text])[0]

    @classmethod
    def load(
        cls, index_dir: Path, checkpoints: Path | None = None, clip_weights: Path | None = None
    ) -> Catalog:
        """Everything on the CPU. The checkpoints must be the ones the index was built from."""
        index = load_index(index_dir)
        models = []
        if checkpoints is not None:
            from object_search.models.checkpoint import load_model

            for task in ("classification", "attributes"):
                source = index.manifest["checkpoints"][task]
                models.append(load_model(checkpoints / source["file"], source["sha256"]))
        clip = None
        if clip_weights is not None and index.clip_vectors is not None:
            from object_search.retrieval.clip_encoder import load_clip

            clip = load_clip(clip_weights)
        return cls(index, *models, clip=clip)

    def search(self, text: str, k: int = 5) -> SearchAnswer:
        query = self.index.vocabulary.parse(text)
        if query.class_labels:
            method, scores = "labels", self.index.field_scores(query)
        elif not text.strip():
            raise ValueError("write what to search for")
        elif self._clip is None:
            raise ValueError(f"no known object in {text!r}; name one, e.g. 'blue water bottle'")
        else:
            method, scores = "clip", self.index.text_scores(self._text_vector(text))
        return SearchAnswer(query, method, self._hits(scores, k))

    def search_fields(
        self, class_label: str, color: str | None = None, material: str | None = None, k: int = 5
    ) -> SearchAnswer:
        """The same search for a known class, color and material instead of a text."""
        query = Query("", (class_label,), color, material)
        return SearchAnswer(query, "labels", self._hits(self.index.field_scores(query), k))

    def _hits(self, scores: np.ndarray, k: int) -> tuple[Hit, ...]:
        photos = self.index.photos
        return tuple(
            Hit(
                int(row),
                photos["image_path"][row],
                photos["caption"][row],
                photos["class_label"][row],
                float(scores[row]),
            )
            for row in top_k(scores, k)
        )

    def predict(self, photo: Any, top: int = TOP_CLASSES) -> Prediction:
        """Class and attributes of one PIL photo of any size."""
        if self._class_model is None or self._attribute_model is None:
            raise ValueError("no models are loaded; give the folder of checkpoints")
        table = self.index.probabilities
        found = _run_model(self._class_model, photo)[""]
        best = top_k(found, top)
        attributes = {}
        for group, probabilities in _run_model(self._attribute_model, photo).items():
            choice = int(probabilities.argmax())
            value = table.attribute_values[group][choice]
            attributes[group] = (value, float(probabilities[choice]))
        return Prediction(tuple((table.class_names[i], float(found[i])) for i in best), attributes)


def open_photo(source: Any, formats: Sequence[str] | None = None) -> Any:
    """A photo from a path or an open file as RGB, turned upright; huge images are refused.

    `formats` are the file types to accept, by Pillow's names; None accepts all it can read.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source, formats=formats) as photo:
                if photo.width * photo.height > MAX_PHOTO_PIXELS:
                    raise PhotoTooLargeError("the photo is too large")
                return ImageOps.exif_transpose(photo).convert("RGB")
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as error:
        raise PhotoTooLargeError("the photo is too large") from error
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        if isinstance(error, FileNotFoundError):
            raise
        raise ValueError("this file is not a photo that can be read") from error


def _run_model(loaded: tuple[Any, Mapping[str, Any]], photo: Any) -> dict[str, np.ndarray]:
    """Probabilities per attribute group, or under "" for a class model."""
    import torch

    from object_search.features.transforms import build_transform

    model, checkpoint = loaded
    config = checkpoint["config"]
    transform = build_transform(config["model_name"], False, config["input_size"])
    small = photo.resize((TRAINING_PHOTO_SIZE, TRAINING_PHOTO_SIZE))
    with torch.inference_mode():
        outputs = model(transform(small)[None])
    if not isinstance(outputs, dict):
        outputs = {"": outputs}
    return {name: torch.softmax(logits[0], 0).numpy() for name, logits in outputs.items()}
