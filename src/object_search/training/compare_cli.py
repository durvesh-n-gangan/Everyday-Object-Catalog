"""`objsearch compare-recipes`: choose between a reference recipe and others on validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from object_search.data.dataset import TASKS
from object_search.training.compare import best_recipe, finished_runs
from object_search.training.recipe import BASELINE


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoints", type=Path, required=True, help="folder of finished runs")
    parser.add_argument("--dataset-version", required=True, help="e.g. v2")
    parser.add_argument("--candidate", nargs="+", default=["modern"], help="recipes to compare")
    parser.add_argument(
        "--reference", default=BASELINE, help="the recipe the candidates were built from"
    )
    parser.add_argument("--task", choices=TASKS, help="choose for one task only")
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write")


def run(args: argparse.Namespace) -> int:
    try:
        runs = finished_runs(args.checkpoints, args.dataset_version)
        if not runs:
            raise ValueError(f"no finished {args.dataset_version} runs in {args.checkpoints}")
        result = best_recipe(runs, args.candidate, args.reference, args.task)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    print(f"chosen recipe: {result['chosen']} ({result['reason']})")
    return 0
