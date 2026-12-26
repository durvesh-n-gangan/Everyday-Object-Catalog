"""Compare two training recipes fairly: same models, same seeds, validation photos only."""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from object_search.training.recipe import BASELINE, DEFAULT_SEED

MIN_SEEDS = 2


def finished_runs(directory: Path, version: str) -> list[dict[str, Any]]:
    """The manifests of all finished runs on one dataset version, by run name."""
    paths = sorted(directory.glob("*_manifest.json"))
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return [manifest for manifest in manifests if manifest["dataset_version"] == version]


def search_pair(
    runs: Sequence[Mapping[str, Any]], recipe: str = BASELINE, model_name: str | None = None
) -> tuple[str, str]:
    """(class run, attribute run) of one model trained on all teams, the pair a search needs.

    Without `model_name`, the model whose classes scored best on validation photos.
    """
    found: dict[str, dict[str, Mapping[str, Any]]] = {}
    for run in runs:
        name = run["recipe"]["model_name"]
        if (run["dataset"], run["seed"], run["recipe"]["recipe"]) == ("D2", DEFAULT_SEED, recipe):
            found.setdefault(name, {})[run["task"]] = run
    pairs = [
        pair
        for name, pair in found.items()
        if {"classification", "attributes"} <= set(pair) and model_name in (None, name)
    ]
    if not pairs:
        wanted = model_name or "any model"
        raise ValueError(f"no finished {recipe} class and attribute runs on D2 for {wanted}")
    best = max(pairs, key=lambda pair: pair["classification"]["best_val_macro_f1"])
    return best["classification"]["run_name"], best["attributes"]["run_name"]


def seed_scores(runs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, dict[int, float]]]:
    """recipe -> model -> seed -> validation macro-F1, for classes on all teams' photos (D2)."""
    scores: dict[str, dict[str, dict[int, float]]] = {}
    for run in runs:
        if (run["task"], run["dataset"]) == ("classification", "D2"):
            by_model = scores.setdefault(run["recipe"]["recipe"], {})
            by_seed = by_model.setdefault(run["recipe"]["model_name"], {})
            by_seed[run["seed"]] = run["best_val_macro_f1"]
    return scores


def compare_recipes(runs: Sequence[Mapping[str, Any]], candidate: str) -> dict[str, Any]:
    """Choose `candidate` only if it helps every model, by more than seeds differ on average.

    Without at least two shared seeds per model there is no fair comparison: the baseline stays.
    Once the attribute and Team 16 runs of both recipes are there too, the candidate must also not
    make either group worse by more than that. Each group is averaged, because one Team 16 run is
    scored on only about a hundred photos.
    """
    scores = seed_scores(runs)
    old, new = scores.get(BASELINE, {}), scores.get(candidate, {})
    result: dict[str, Any] = {"baseline": BASELINE, "candidate": candidate, "models": {}}
    spreads = []
    for model in sorted(set(old) | set(new)):
        seeds = sorted(set(old.get(model, {})) & set(new.get(model, {})))
        row: dict[str, Any] = {"seeds": seeds}
        if len(seeds) >= MIN_SEEDS:
            for name, found in ((BASELINE, old), (candidate, new)):
                values = [found[model][seed] for seed in seeds]
                spreads.append(statistics.stdev(values))
                row[name] = {"mean": statistics.fmean(values), "std": spreads[-1]}
            row["gain"] = row[candidate]["mean"] - row[BASELINE]["mean"]
        result["models"][model] = row
    gains = [row["gain"] for row in result["models"].values() if "gain" in row]
    if not gains or len(gains) < len(result["models"]):
        reason = f"not enough finished runs to compare (needs {MIN_SEEDS} shared seeds per model)"
        return {**result, "chosen": BASELINE, "reason": reason}
    gain, spread = statistics.fmean(gains), statistics.fmean(spreads)
    better = min(gains) > 0 and gain > spread
    reason = (
        f"average gain {gain:+.4f} against a spread between seeds of {spread:.4f}; "
        f"{'every model improved' if min(gains) > 0 else 'not every model improved'}"
    )
    changes = _other_changes(runs, candidate)
    worse = [name for name, change in changes.items() if change < -spread]
    if better and worse:
        better = False
        reason += f"; but worse on {' and '.join(worse)}"
    chosen = candidate if better else BASELINE
    return {**result, "other_changes": changes, "chosen": chosen, "reason": reason}


def _other_changes(runs: Sequence[Mapping[str, Any]], candidate: str) -> dict[str, float]:
    """Average change in validation macro-F1 on attributes and on Team 16's classes (seed 42)."""
    scores: dict[tuple[str, str, str], dict[str, float]] = {}
    for run in runs:
        if run["seed"] == DEFAULT_SEED:
            key = (run["recipe"]["model_name"], run["task"], run["dataset"])
            scores.setdefault(key, {})[run["recipe"]["recipe"]] = run["best_val_macro_f1"]
    groups: dict[str, list[float]] = {}
    for (_, task, dataset), found in scores.items():
        if (task, dataset) != ("classification", "D2") and {BASELINE, candidate} <= set(found):
            name = "attributes" if task == "attributes" else "Team 16's classes"
            groups.setdefault(name, []).append(found[candidate] - found[BASELINE])
    return {name: statistics.fmean(changes) for name, changes in sorted(groups.items())}
