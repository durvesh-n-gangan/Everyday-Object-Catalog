"""`objsearch build-index`: run the models and CLIP over a photo pool and save the search index."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from object_search.data.label_space import clean_table_path
from object_search.data.manifest import compute_md5
from object_search.retrieval.clip_encoder import CLIP_REVISION, DEFAULT_WEIGHTS_DIR
from object_search.retrieval.index import MANIFEST_FILE, build_index, load_index, save_index
from object_search.training.compare import finished_runs, search_pair
from object_search.training.recipe import BASELINE


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoints", type=Path, required=True, help="folder of finished runs")
    parser.add_argument("--dataset-version", required=True, help="e.g. v2")
    parser.add_argument("--split", choices=("val", "test"), default="val", help="photos to search")
    parser.add_argument("--recipe", default=BASELINE)
    parser.add_argument("--attribute-recipe", help="for the attribute run (default: --recipe)")
    parser.add_argument("--model", help="model name (default: the best one on validation photos)")
    parser.add_argument("--output", type=Path, required=True, help="folder of the index")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--no-clip", action="store_true", help="leave out CLIP (no free text)")
    parser.add_argument("--clip-weights", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument(
        "--prepare-clip", action="store_true", help="download the pinned CLIP first (about 600 MB)"
    )


def run(args: argparse.Namespace) -> int:
    try:
        import torch

        from object_search.models.checkpoint import sha256_file
        from object_search.retrieval.clip_encoder import load_clip, prepare_weights
        from object_search.training.runner import pick_device

        root = Path(".")
        device = pick_device(args.device, torch.cuda.is_available())
        runs = finished_runs(args.checkpoints, args.dataset_version)
        names = search_pair(runs, args.recipe, args.model, args.attribute_recipe)
        class_run, attribute_run = (args.checkpoints / f"{name}.pth" for name in names)
        source = {
            "split": args.split,
            "data_md5": compute_md5(clean_table_path(root, args.dataset_version)),
            "checkpoints": [sha256_file(class_run), sha256_file(attribute_run)],
            "clip": None if args.no_clip else CLIP_REVISION,
        }
        if (args.output / MANIFEST_FILE).is_file() and _source(args.output) == source:
            print(f"{args.output} is up to date")
            return 0
        clip = None
        if not args.no_clip:
            if args.prepare_clip and not args.clip_weights.exists():
                prepare_weights(args.clip_weights)
            clip = load_clip(args.clip_weights, device)
        index = build_index(
            root, class_run, attribute_run, args.dataset_version, args.split, device, clip
        )
        save_index(index, args.output)
    except ModuleNotFoundError as error:
        print(f"error: {error}; install the ml extra: uv sync --extra ml", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"{len(index.photos)} {args.split} photos indexed with {names[0]} in {args.output}")
    return 0


def _source(directory: Path) -> dict[str, Any] | None:
    """What an index was built from, or None if its files cannot be read."""
    try:
        manifest = load_index(directory).manifest
        return {
            "split": manifest["split"],
            "data_md5": manifest["data_md5"],
            "checkpoints": [
                manifest["checkpoints"][task]["sha256"] for task in ("classification", "attributes")
            ],
            "clip": manifest["clip_revision"],
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
