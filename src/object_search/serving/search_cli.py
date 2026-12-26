"""`objsearch search`: find photos for a short text, e.g. "blue plastic water bottle"."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from object_search.data.captions import object_name
from object_search.retrieval.clip_encoder import DEFAULT_WEIGHTS_DIR
from object_search.serving.catalog import Catalog


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("text", nargs="+", help="what to look for")
    parser.add_argument("--index", type=Path, required=True, help="folder of the search index")
    parser.add_argument("--top", type=int, default=5, help="how many photos to show")
    parser.add_argument("--output", type=Path, help="also save the photos as one picture")
    parser.add_argument("--clip-weights", type=Path, default=DEFAULT_WEIGHTS_DIR)


def run(args: argparse.Namespace) -> int:
    from object_search.evaluation.figures import draw_gallery

    text = " ".join(args.text)
    try:
        # Without CLIP's weights, texts that name a known object still work.
        clip_weights = args.clip_weights if args.clip_weights.exists() else None
        answer = Catalog.load(args.index, clip_weights=clip_weights).search(text, args.top)
        if args.output is not None:
            captions = [f"{object_name(hit.class_label)}\n{hit.score:.2f}" for hit in answer.hits]
            paths = [Path(hit.image_path) for hit in answer.hits]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            draw_gallery(paths, captions, text, columns=5).savefig(args.output, dpi=120)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(answer.explanation)
    for hit in answer.hits:
        print(f"{hit.score:.3f}  {hit.image_path}  {hit.caption}")
    return 0
