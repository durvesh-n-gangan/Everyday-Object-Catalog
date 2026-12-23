"""The CLIP weights must match their manifest before anything loads them (no torch needed)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from object_search.retrieval.clip_encoder import load_clip, verify_weights


def write_weights(directory: Path, content: bytes, recorded: str) -> None:
    (directory / "model.safetensors").write_bytes(content)
    (directory / "manifest.json").write_text(json.dumps({"safetensors_sha256": recorded}))


def test_matching_weights_pass(tmp_path: Path) -> None:
    write_weights(tmp_path, b"weights", hashlib.sha256(b"weights").hexdigest())

    verify_weights(tmp_path)


def test_swapped_weights_are_refused_before_loading(tmp_path: Path) -> None:
    write_weights(tmp_path, b"tampered", hashlib.sha256(b"weights").hexdigest())

    with pytest.raises(ValueError, match="does not match"):
        load_clip(tmp_path)


def test_missing_weights_or_manifest_are_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no CLIP weights"):
        verify_weights(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(FileNotFoundError, match="manifest"):
        verify_weights(tmp_path)
