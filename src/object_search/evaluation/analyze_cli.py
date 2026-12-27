"""`objsearch analyze`: evaluate all finished runs of one recipe, with tables and figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from object_search.evaluation.report import write_metrics

SUMMARY_FILE = "summary.json"
TABLES_FILE = "summary.md"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoints", type=Path, required=True, help="folder of finished runs")
    parser.add_argument("--dataset-version", required=True, help="e.g. v2")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--recipe", default="baseline")
    parser.add_argument("--attribute-recipe", help="for the attribute runs (default: --recipe)")
    parser.add_argument("--output", type=Path, required=True, help="folder for tables and figures")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--overwrite", action="store_true", help="replace an earlier analysis")


def run(args: argparse.Namespace) -> int:
    summary_path = args.output / SUMMARY_FILE
    if summary_path.exists() and not args.overwrite:
        print(
            f"error: {summary_path} exists already; test photos are meant to be scored once "
            "(use --overwrite to repeat it)",
            file=sys.stderr,
        )
        return 2
    try:
        import torch

        from object_search.evaluation.analysis import analyze
        from object_search.evaluation.figures import save_figures
        from object_search.evaluation.tables import report_tables
        from object_search.training.compare import finished_runs
        from object_search.training.runner import pick_device

        device = pick_device(args.device, torch.cuda.is_available())
        root = Path(".")
        runs = finished_runs(args.checkpoints, args.dataset_version)
        summary, material = analyze(
            root,
            args.checkpoints,
            runs,
            args.recipe,
            args.dataset_version,
            args.split,
            device,
            args.attribute_recipe,
        )
        figures = save_figures(summary, material, root, args.output)
        tables = report_tables(summary)
        (args.output / TABLES_FILE).write_text(tables, encoding="utf-8")
        # Written last, so an analysis that stopped halfway can simply be run again.
        write_metrics(summary_path, summary, args.dataset_version, source=str(args.checkpoints))
    except ModuleNotFoundError as error:
        print(f"error: {error}; install the ml extra: uv sync --extra ml", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(tables)
    print(f"{len(figures)} figures and the tables are in {args.output}")
    return 0
