"""`objsearch benchmark`: precision, recall and average precision of photo search."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from object_search.evaluation.report import write_metrics
from object_search.retrieval.benchmark import BenchmarkQuery, build_queries, run_benchmark
from object_search.retrieval.clip_encoder import DEFAULT_WEIGHTS_DIR
from object_search.retrieval.index import SearchIndex, load_index
from object_search.retrieval.query import Query

Method = Callable[[BenchmarkQuery], np.ndarray]


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--index", type=Path, nargs="+", required=True, help="indexes of the same photos"
    )
    parser.add_argument("--output", type=Path, required=True, help="metrics JSON to write")
    parser.add_argument("--clip-weights", type=Path, default=DEFAULT_WEIGHTS_DIR)


def run(args: argparse.Namespace) -> int:
    try:
        indexes = {folder.name: load_index(folder) for folder in args.index}
        if len(indexes) != len(args.index):
            raise ValueError("the index folders need different names")
        first = next(iter(indexes.values()))
        pool = list(first.photos["image_path"])
        if any(list(index.photos["image_path"]) != pool for index in indexes.values()):
            raise ValueError("the indexes hold different photos")
        clip = None
        if first.clip_vectors is not None:
            from object_search.retrieval.clip_encoder import load_clip

            clip = load_clip(args.clip_weights)
        labels, attributes = list(first.photos["class_label"]), list(first.photos["attributes"])
        queries = build_queries(labels, attributes)
        results = run_benchmark(queries, labels, attributes, methods(indexes, clip))
        manifest = first.manifest
        document = {
            "split": manifest["split"],
            "photos": len(labels),
            "queries": [query.text for query in queries],
            "results": results,
        }
        source = ", ".join(map(str, args.index))
        write_metrics(args.output, document, manifest["dataset_version"], source=source)
    except ModuleNotFoundError as error:
        print(f"error: {error}; install the ml extra: uv sync --extra ml", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{len(queries)} queries over {len(labels)} {manifest['split']} photos\n")
    print("| Search method | Precision@5 | Recall@10 | Mean average precision |")
    print("|---|---|---|---|")
    for name, row in results.items():
        cells = [row[k] for k in ("precision_at_5", "recall_at_10", "average_precision")]
        print(f"| {name} | " + " | ".join(f"{cell:.3f}" for cell in cells) + " |")
    return 0


def methods(indexes: dict[str, SearchIndex], clip: Any) -> dict[str, Method]:
    """CLIP alone, then each index by exact labels and by reading the query's words."""
    found: dict[str, Method] = {}
    if clip is not None:
        first = next(iter(indexes.values()))
        found["CLIP zero-shot"] = lambda q: first.text_scores(clip.encode_texts([q.text])[0])
    for name, index in indexes.items():
        found[f"{name}, labels"] = lambda q, i=index: i.field_scores(_exact(q, i))
        found[f"{name}, text"] = lambda q, i=index: i.field_scores(i.vocabulary.parse(q.text))
    return found


def _exact(query: BenchmarkQuery, index: SearchIndex) -> Query:
    """The query's labels, without a color or material too rare for the models to have learned."""
    known = index.manifest["attribute_values"]
    color = query.color if query.color in known.get("color", ()) else None
    material = query.material if query.material in known.get("material", ()) else None
    return Query(query.text, (query.class_label,), color, material)
