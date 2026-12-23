"""`objsearch evaluate`: score a predictions file and write the metrics as JSON.

The predictions CSV needs `target` and `prediction` columns (class labels). An optional
`instance_id` column adds object-level results. The class list comes from the cleaned table,
so classes with no photo in the file still count in `macro_f1_all_classes`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from object_search.evaluation.metrics import classification_metrics
from object_search.evaluation.objects import object_level
from object_search.evaluation.report import write_metrics

PROCESSED_DIR = Path("data") / "processed"


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--predictions", type=Path, required=True, help="CSV with target,prediction"
    )
    parser.add_argument("--output", type=Path, required=True, help="metrics JSON to write")
    parser.add_argument("--dataset-version", required=True, help="e.g. v1 or v2")
    parser.add_argument(
        "--classes-from",
        type=Path,
        default=None,
        help="cleaned table whose class_label column lists every class "
        f"(default: {PROCESSED_DIR.as_posix()}/<dataset-version>/clean.csv)",
    )


def run(args: argparse.Namespace) -> int:
    try:
        predictions = pd.read_csv(args.predictions, dtype=str, keep_default_na=False)
        missing = {"target", "prediction"} - set(predictions.columns)
        if missing:
            raise ValueError(f"{args.predictions} is missing columns: {sorted(missing)}")
        classes_from = args.classes_from or PROCESSED_DIR / args.dataset_version / "clean.csv"
        classes = sorted(pd.read_csv(classes_from, usecols=["class_label"])["class_label"].unique())
        targets, guesses = list(predictions["target"]), list(predictions["prediction"])
        metrics: dict[str, object] = {
            "classification": classification_metrics(targets, guesses, classes)
        }
        if "instance_id" in predictions.columns:
            correct = [t == p for t, p in zip(targets, guesses, strict=True)]
            metrics["objects"] = object_level(list(predictions["instance_id"]), correct)
        document = write_metrics(
            args.output, metrics, args.dataset_version, source=str(args.predictions)
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(document["metrics"], indent=2, sort_keys=True))
    return 0
