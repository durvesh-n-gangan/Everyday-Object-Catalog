"""`objsearch compare-recipes`: choose between the baseline and another recipe on validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from object_search.training.compare import compare_recipes, finished_runs


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoints", type=Path, required=True, help="folder of finished runs")
    parser.add_argument("--dataset-version", required=True, help="e.g. v2")
    parser.add_argument("--candidate", default="modern", help="the recipe to compare")
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write")


def run(args: argparse.Namespace) -> int:
    try:
        runs = finished_runs(args.checkpoints, args.dataset_version)
        if not runs:
            raise ValueError(f"no finished {args.dataset_version} runs in {args.checkpoints}")
        result = compare_recipes(runs, args.candidate)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    print(f"chosen recipe: {result['chosen']} ({result['reason']})")
    return 0
