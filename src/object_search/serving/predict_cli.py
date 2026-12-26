"""`objsearch predict`: the class and attributes of a photo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from object_search.data.captions import object_name
from object_search.serving.catalog import Catalog, open_photo


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("photos", type=Path, nargs="+", help="photo files")
    parser.add_argument("--index", type=Path, required=True, help="folder of the search index")
    parser.add_argument("--checkpoints", type=Path, required=True, help="folder of its models")


def run(args: argparse.Namespace) -> int:
    try:
        catalog = Catalog.load(args.index, args.checkpoints)
        for path in args.photos:
            prediction = catalog.predict(open_photo(path))
            guesses = ", ".join(f"{object_name(c)} {p:.0%}" for c, p in prediction.classes)
            values = ", ".join(f"{g} {v} {p:.0%}" for g, (v, p) in prediction.attributes.items())
            print(f"{path}\n  object: {guesses}\n  attributes: {values}")
    except ModuleNotFoundError as error:
        print(f"error: {error}; install the ml extra: uv sync --extra ml", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0
