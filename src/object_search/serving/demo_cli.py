"""`objsearch demo`: open a page on this computer to search photos and describe new ones."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from object_search.retrieval.clip_encoder import DEFAULT_WEIGHTS_DIR
from object_search.serving.catalog import Catalog
from object_search.serving.demo import make_server


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", type=Path, required=True, help="folder of the search index")
    parser.add_argument("--checkpoints", type=Path, required=True, help="folder of its models")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--clip-weights", type=Path, default=DEFAULT_WEIGHTS_DIR)


def run(args: argparse.Namespace) -> int:
    try:
        # Without CLIP's weights, texts that name a known object still work.
        clip_weights = args.clip_weights if args.clip_weights.exists() else None
        catalog = Catalog.load(args.index, args.checkpoints, clip_weights)
        server = make_server(catalog, Path("."), args.port)
    except ModuleNotFoundError as error:
        print(f"error: {error}; install the ml extra: uv sync --extra ml", file=sys.stderr)
        return 2
    except (OSError, ValueError, OverflowError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"Open http://127.0.0.1:{server.server_port} (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()
    return 0
