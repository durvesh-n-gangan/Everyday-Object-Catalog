"""The search index: every pool photo's model probabilities and CLIP vector, saved to disk.

An index holds everything a search needs except CLIP's text side, so searching never runs a model
on the pool again. Its manifest names the checkpoints and data it came from.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from object_search.data.captions import object_name
from object_search.data.contracts import check_image_paths
from object_search.data.corrections import load_class_names, load_value_names
from object_search.data.dataset import PhotoDataset, make_loader
from object_search.data.label_space import clean_table_path, load_table
from object_search.data.manifest import compute_md5
from object_search.retrieval.clip_encoder import CLIP_REVISION
from object_search.retrieval.query import Query, Vocabulary, build_vocabulary
from object_search.retrieval.scorer import ProbabilityTable, cosine_scores, structured_scores

ARRAYS_FILE = "index.npz"
MANIFEST_FILE = "index.json"
PHOTO_COLUMNS = ("image_path", "class_label", "attributes", "caption", "instance_id")
REFERENCE_DIR = Path("data") / "reference"


@dataclass(frozen=True)
class SearchIndex:
    photos: pd.DataFrame  # PHOTO_COLUMNS, one row per pool photo
    probabilities: ProbabilityTable
    clip_vectors: np.ndarray | None  # (photos, 512), unit length
    vocabulary: Vocabulary
    manifest: Mapping[str, Any]

    def field_scores(self, query: Query) -> np.ndarray:
        """P(class) x P(color) x P(material), adding up the classes a general word covers."""
        if not query.class_labels:
            raise ValueError(f"no known object in {query.text!r}")
        return np.sum(
            [
                structured_scores(self.probabilities, label, query.color, query.material)
                for label in query.class_labels
            ],
            axis=0,
        )

    def text_scores(self, text_vector: np.ndarray) -> np.ndarray:
        if self.clip_vectors is None:
            raise ValueError("this index was built without CLIP vectors")
        return cosine_scores(text_vector, self.clip_vectors)


def build_index(
    root: Path,
    class_checkpoint: Path,
    attribute_checkpoint: Path,
    version: str,
    split: str,
    device: str = "cpu",
    clip: Any = None,
) -> SearchIndex:
    """Run both models, and CLIP when an encoder is given, over one split of a dataset version."""
    from PIL import Image
    from scipy.special import softmax

    from object_search.evaluation.predict import CLASS_OUTPUT, predict
    from object_search.features.transforms import build_transform
    from object_search.models.checkpoint import label_space_of, load_model, sha256_file

    table = load_table(root, version)
    pool = table.loc[table["split"] == split, list(PHOTO_COLUMNS)].reset_index(drop=True)
    if pool.empty:
        raise ValueError(f"{version} has no {split} photos")
    probabilities: dict[str, np.ndarray] = {}
    spaces = {}
    checkpoints = {"classification": class_checkpoint, "attributes": attribute_checkpoint}
    for task, path in checkpoints.items():
        model, checkpoint = load_model(path)
        config = checkpoint["config"]
        if config["task"] != task:
            raise ValueError(f"{path} was trained for {config['task']}, not {task}")
        spaces[task] = label_space_of(config)
        transform = build_transform(config["model_name"], False, config["input_size"])
        photos = PhotoDataset(pool, root, task, spaces[task], transform)
        outputs, _ = predict(model.to(device), make_loader(photos, 64), device, amp=device != "cpu")
        for name, logits in outputs.items():
            probabilities[name] = softmax(logits.numpy(), axis=1).astype(np.float32)
    vectors = None
    if clip is not None:
        chunks = []
        for start in range(0, len(pool), 512):  # opened in parts to keep memory low
            photos = []
            for path in pool["image_path"][start : start + 512]:
                with Image.open(root / path) as photo:
                    photos.append(photo.convert("RGB"))
            chunks.append(clip.encode_images(photos))
        vectors = np.concatenate(chunks).astype(np.float32)
    manifest = {
        "dataset_version": version,
        "split": split,
        "data_md5": compute_md5(clean_table_path(root, version)),
        "checkpoints": {
            task: {"file": path.name, "sha256": sha256_file(path)}
            for task, path in checkpoints.items()
        },
        "clip_revision": None if vectors is None else CLIP_REVISION,
        "class_names": list(spaces["classification"].class_names),
        "attribute_values": {k: list(v) for k, v in spaces["attributes"].attributes.items()},
        **other_words(root, version),
    }
    return make_index(pool, probabilities.pop(CLASS_OUTPUT), probabilities, vectors, manifest)


def save_index(index: SearchIndex, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {f"attribute_{k}": v for k, v in index.probabilities.attribute_probs.items()}
    if index.clip_vectors is not None:
        arrays["clip"] = index.clip_vectors
    np.savez(directory / ARRAYS_FILE, classes=index.probabilities.class_probs, **arrays)
    photos = {column: index.photos[column].tolist() for column in PHOTO_COLUMNS}
    text = json.dumps({**index.manifest, "photos": photos}, indent=1) + "\n"
    (directory / MANIFEST_FILE).write_text(text, encoding="utf-8")


def load_index(directory: Path) -> SearchIndex:
    path = directory / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no search index in {directory}; run objsearch build-index")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    pool = pd.DataFrame(manifest.pop("photos"))
    check_image_paths(pool["image_path"])  # the demo page serves these files
    with np.load(directory / ARRAYS_FILE) as arrays:
        attributes = {k: arrays[f"attribute_{k}"] for k in manifest["attribute_values"]}
        vectors = arrays.get("clip")
        return make_index(pool, arrays["classes"], attributes, vectors, manifest)


def make_index(
    pool: pd.DataFrame,
    class_probs: np.ndarray,
    attribute_probs: Mapping[str, np.ndarray],
    vectors: np.ndarray | None,
    manifest: Mapping[str, Any],
) -> SearchIndex:
    """An index from its parts; `manifest` names the classes, values and other words."""
    names = tuple(manifest["class_names"])
    values = {group: tuple(found) for group, found in manifest["attribute_values"].items()}
    vocabulary = build_vocabulary(names, values, manifest["class_words"], manifest["value_words"])
    table = ProbabilityTable(names, class_probs, values, attribute_probs)
    return SearchIndex(pool, table, vectors, vocabulary, manifest)


def other_words(root: Path, version: str) -> dict[str, Sequence[Sequence[str]]]:
    """The teams' words for each class, and the spellings that version 2 merged."""
    mapping = pd.read_csv(root / REFERENCE_DIR / "class_mapping.csv", dtype=str)
    words = [
        (raw.replace("_", " "), label)
        for raw, label in zip(mapping["raw_class_label"], mapping["class_label"], strict=True)
    ]
    if version == "v1":
        return {"class_words": words, "value_words": []}
    names = load_class_names(root / REFERENCE_DIR / "v2_class_names.csv")
    renamed = dict(zip(names["class_label"], names["new_label"], strict=True))
    words = [(word, renamed.get(label, label)) for word, label in words]
    words += [(object_name(old), new) for old, new in renamed.items()]
    merged = load_value_names(root / REFERENCE_DIR / "v2_value_names.csv")
    values = merged[["attribute", "value", "new_value"]].itertuples(index=False, name=None)
    return {
        "class_words": words,
        "value_words": [(g, w.replace("_", " "), v) for g, w, v in values],
    }
