"""`objsearch serve`: the web API and its page.

Without an API key it answers only this computer. To answer other computers, set the key in the
OBJSEARCH_API_KEY environment variable; it is not an option, because options show in process lists.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from object_search.retrieval.clip_encoder import DEFAULT_WEIGHTS_DIR
from object_search.serving.catalog import Catalog

KEY_VARIABLE = "OBJSEARCH_API_KEY"
MIN_KEY_LENGTH = 16
LOOPBACK = ("127.0.0.1", "localhost", "::1")
RUNNING = 2  # predictions or searches at the same time; each may use half of the processor
MAX_CONNECTIONS = 100


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", type=Path, required=True, help="folder of the search index")
    parser.add_argument("--checkpoints", type=Path, required=True, help="folder of its models")
    parser.add_argument("--host", default="127.0.0.1", help=f"others need ${KEY_VARIABLE}")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--rate-limit", type=int, default=30, help="searches and photos per minute; 0 = no limit"
    )
    parser.add_argument("--clip-weights", type=Path, default=DEFAULT_WEIGHTS_DIR)


def run(args: argparse.Namespace) -> int:
    key = os.environ.get(KEY_VARIABLE) or None
    if key is None and args.host not in LOOPBACK:
        print(f"error: set {KEY_VARIABLE} to answer other computers", file=sys.stderr)
        return 2
    if key is not None and len(key) < MIN_KEY_LENGTH:
        print(f"error: {KEY_VARIABLE} needs {MIN_KEY_LENGTH} characters or more", file=sys.stderr)
        return 2
    try:
        import uvicorn

        from object_search.serving.api import create_app
        from object_search.serving.guard import RateLimiter, Slots

        # Without CLIP's weights, texts that name a known object still work.
        clip_weights = args.clip_weights if args.clip_weights.exists() else None
        catalog = Catalog.load(args.index, args.checkpoints, clip_weights)
        _limit_threads()
        limiter = RateLimiter(args.rate_limit)
        app = create_app(catalog, Path("."), key, limiter, Slots(RUNNING))
    except ModuleNotFoundError as error:
        message = f"error: {error}; install the libraries: uv sync --extra ml --extra serve"
        print(message, file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(f"Open http://{args.host}:{args.port}/ui (Ctrl+C stops it)", flush=True)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        access_log=False,  # the guard logs each request, without what was searched for
        proxy_headers=False,  # a client could name any address for the rate limit
        server_header=False,
        limit_concurrency=MAX_CONNECTIONS,
        log_level="warning",
    )
    return 0


def _limit_threads() -> None:
    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or RUNNING) // RUNNING))
