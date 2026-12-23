"""`objsearch train`: train one model on one task and dataset."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from object_search.data.dataset import TASKS
from object_search.data.label_space import DATASETS
from object_search.training.recipe import DEFAULT_SEED, load_recipe
from object_search.training.runner import Experiment, run_experiment

DEFAULT_OUTPUT_DIR = Path("artifacts") / "checkpoints"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path, required=True, help="recipe, e.g. configs/train/mobilevit_s.toml"
    )
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument(
        "--dataset", choices=DATASETS, required=True, help="D1 = Team16 only, D2 = all teams"
    )
    parser.add_argument("--dataset-version", required=True, help="e.g. v1 or v2")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--epochs", type=int, help="replace the recipe's max_epochs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--no-pretrained", action="store_true", help="start from random weights (no download)"
    )
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument(
        "--resume",
        action="store_true",
        help="continue an unfinished run; start it if new, skip it if finished",
    )
    existing.add_argument("--overwrite", action="store_true", help="train again from scratch")


def run(args: argparse.Namespace) -> int:
    try:
        recipe = load_recipe(args.config)
        if args.epochs is not None:
            recipe = replace(recipe, max_epochs=args.epochs)
        experiment = Experiment(
            recipe,
            args.task,
            args.dataset,
            args.dataset_version,
            args.seed,
            pretrained=not args.no_pretrained,
        )
        run_experiment(
            Path("."), experiment, args.output_dir, args.device, args.resume, args.overwrite
        )
    except ModuleNotFoundError as error:
        print(f"error: {error}; install the ml extra: uv sync --extra ml", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0
