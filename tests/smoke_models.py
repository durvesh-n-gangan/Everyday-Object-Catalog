"""Make a tiny dataset, two tiny trained models and their index, to try the Docker image with.

python tests/smoke_models.py artifacts/smoke
"""

from __future__ import annotations

import sys
from pathlib import Path

from helpers import REFERENCE_HEADERS
from object_search.retrieval.index import build_index, save_index
from object_search.training.recipe import Recipe
from object_search.training.runner import Experiment, run_experiment
from training_fixtures import RECIPE, TINY_MODEL, write_training_repo


def main(root: Path) -> None:
    root.mkdir(parents=True)
    write_training_repo(root)
    words = root / "data" / "reference" / "class_mapping.csv"
    words.parent.mkdir(parents=True, exist_ok=True)
    words.write_text(REFERENCE_HEADERS["class_mapping.csv"])
    recipe = Recipe(**{**RECIPE, "max_epochs": 1})
    runs = []
    for task in ("classification", "attributes"):
        run_experiment(root, Experiment(recipe, task, "D2", "v1", pretrained=False), root / "runs")
        runs.append(root / "runs" / f"M2_{TINY_MODEL}_{task}_D2_v1.pth")
    save_index(build_index(root, *runs, "v1", "val"), root / "index")
    (root / "weights").mkdir()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
