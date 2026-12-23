"""Write metrics to JSON, always tagged with the dataset version they were computed on."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def metrics_document(
    metrics: Mapping[str, Any], dataset_version: str, source: str
) -> dict[str, Any]:
    if not dataset_version:
        raise ValueError("every metric must record the dataset version it was computed on")
    return {"dataset_version": dataset_version, "source": source, "metrics": _plain(metrics)}


def write_metrics(
    path: Path, metrics: Mapping[str, Any], dataset_version: str, source: str
) -> dict[str, Any]:
    document = metrics_document(metrics, dataset_version, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return document


def _plain(value: Any) -> Any:
    """Convert numpy scalars and NaN into JSON-safe Python values (NaN becomes null)."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):  # numpy scalar
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
