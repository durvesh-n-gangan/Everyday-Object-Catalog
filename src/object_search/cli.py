"""`objsearch` command-line entry point.

Each command lives in its own module, which provides `configure(parser)` and `run(args) -> int`
and is imported only when that command runs. Commands for later blueprint steps are listed here
already: until their module exists they say which step builds them, so later steps add a module
without editing this file.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType

PLAN = "plans/object-image-search-engine-blueprint.md"


@dataclass(frozen=True)
class Command:
    module: str
    step: str
    summary: str


COMMANDS = MappingProxyType(
    {
        "data": Command(
            "object_search.data.cli", "S1", "Build or verify the data checksum manifest"
        ),
        "env": Command("object_search.env", "S1", "Report Python, library and CUDA versions"),
        "clean": Command(
            "object_search.data.clean_cli", "S2", "Clean the raw annotations into a dataset"
        ),
        "review": Command(
            "object_search.data.review_cli", "S5", "Contact sheets and object-review progress"
        ),
        "evaluate": Command("object_search.evaluation.cli", "S3", "Compute model metrics"),
        "train": Command("object_search.training.cli", "S7", "Train a model from a config"),
        "compare-recipes": Command(
            "object_search.training.compare_cli", "S8", "Choose between two training recipes"
        ),
        "analyze": Command(
            "object_search.evaluation.analyze_cli", "S9", "Tables and figures for finished runs"
        ),
        "build-index": Command(
            "object_search.retrieval.index_cli", "S10", "Build the photo search index"
        ),
        "benchmark": Command(
            "object_search.retrieval.benchmark_cli", "S11", "Run the retrieval benchmark"
        ),
        "search": Command("object_search.serving.search_cli", "S11", "Find photos for a text"),
        "predict": Command("object_search.serving.predict_cli", "S11", "Describe a photo"),
        "demo": Command("object_search.serving.demo_cli", "S12", "Open a local demo page"),
        "serve": Command("object_search.serving.cli", "S12", "Start the inference API"),
    }
)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    parser = _top_level_parser()
    if not args:
        parser.print_usage(sys.stderr)
        return 2
    if args[0] not in COMMANDS:
        parser.parse_args(args[:1])  # prints help (exit 0) or rejects the unknown command (exit 2)
        return 2

    name, rest = args[0], args[1:]
    command = COMMANDS[name]
    if importlib.util.find_spec(command.module) is None:
        print(
            f"objsearch {name} is not built yet: it is planned for step {command.step} in {PLAN}",
            file=sys.stderr,
        )
        return 2

    module = importlib.import_module(command.module)
    sub_parser = argparse.ArgumentParser(prog=f"objsearch {name}", description=command.summary)
    module.configure(sub_parser)
    return int(module.run(sub_parser.parse_args(rest)))


def _top_level_parser() -> argparse.ArgumentParser:
    width = max(len(name) for name in COMMANDS)
    listing = "\n".join(
        f"  {name:<{width}}  {command.summary}"
        + ("" if importlib.util.find_spec(command.module) else f" (planned: {command.step})")
        for name, command in COMMANDS.items()
    )
    parser = argparse.ArgumentParser(
        prog="objsearch",
        description="Object Image Search Engine tools.",
        epilog=f"commands:\n{listing}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=list(COMMANDS), metavar="COMMAND", help="see below")
    return parser
