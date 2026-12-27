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
    runs: Sequence[Mapping[str, Any]],
    recipe: str = BASELINE,
    model_name: str | None = None,
    attribute_recipe: str | None = None,
) -> tuple[str, str]:
    """(class run, attribute run) of one model trained on all teams, the pair a search needs.

    Without `model_name`, the model whose classes scored best on validation photos. The attribute
    run comes from `attribute_recipe`, or from `recipe` when that is not given.
    """
    recipes = {"classification": recipe, "attributes": attribute_recipe or recipe}
    found: dict[str, dict[str, Mapping[str, Any]]] = {}
    for run in runs:
        name, task = run["recipe"]["model_name"], run["task"]
        wanted = ("D2", DEFAULT_SEED, recipes[task])
        if (run["dataset"], run["seed"], run["recipe"]["recipe"]) == wanted:
            found.setdefault(name, {})[task] = run
    pairs = [
        pair
        for name, pair in found.items()
        if set(recipes) <= set(pair) and model_name in (None, name)
    ]
    if not pairs:
        names = " and ".join(dict.fromkeys(recipes.values()))
        raise ValueError(
            f"no finished {names} class and attribute runs on D2 for {model_name or 'any model'}"
        )
    best = max(pairs, key=lambda pair: pair["classification"]["best_val_macro_f1"])
    return best["classification"]["run_name"], best["attributes"]["run_name"]


def seed_scores(
    runs: Sequence[Mapping[str, Any]], task: str = "classification"
) -> dict[str, dict[str, dict[int, float]]]:
    """recipe -> model -> seed -> validation macro-F1 of one task on all teams' photos (D2)."""
    scores: dict[str, dict[str, dict[int, float]]] = {}
    for run in runs:
        if (run["task"], run["dataset"]) == (task, "D2"):
            by_model = scores.setdefault(run["recipe"]["recipe"], {})
            by_seed = by_model.setdefault(run["recipe"]["model_name"], {})
            by_seed[run["seed"]] = run["best_val_macro_f1"]
    return scores


def best_recipe(
    runs: Sequence[Mapping[str, Any]],
    candidates: Sequence[str],
    reference: str = BASELINE,
    task: str | None = None,
) -> dict[str, Any]:
    """Compare every candidate with `reference` and choose the one that gains most, if any does."""
    compared = {name: compare_recipes(runs, name, reference, task) for name in candidates}
    winners = [name for name, result in compared.items() if result["chosen"] == name]

    def gain(name: str) -> float:
        return statistics.fmean(row["gain"] for row in compared[name]["models"].values())

    chosen = max(winners, key=gain) if winners else reference
    reason = "; ".join(f"{name}: {result['reason']}" for name, result in compared.items())
    return {"task": task, "chosen": chosen, "reason": reason, "compared": compared}


def compare_recipes(
    runs: Sequence[Mapping[str, Any]],
    candidate: str,
    reference: str = BASELINE,
    task: str | None = None,
) -> dict[str, Any]:
    """Choose `candidate` only if it helps every model, by more than seeds differ on average.

    Without at least two shared seeds per model there is no fair comparison: `reference` stays.
    It must be the recipe the candidate was built from; against an older one, the candidate would
    also get the credit for everything its parent had already gained.

    Without `task`, one recipe is chosen for everything: classes on all teams' photos decide, and
    attributes and Team 16's classes must not get worse by more than the seeds differ. With `task`,
    only that task decides, and only its Team 16 runs must not get worse. Each group is averaged,
    because one Team 16 run is scored on only about a hundred photos.
    """
    scores = seed_scores(runs, task or "classification")
    old, new = scores.get(reference, {}), scores.get(candidate, {})
    result: dict[str, Any] = {"reference": reference, "candidate": candidate, "models": {}}
    spreads = []
    for model in sorted(set(old) | set(new)):
        seeds = sorted(set(old.get(model, {})) & set(new.get(model, {})))
        row: dict[str, Any] = {"seeds": seeds}
        if len(seeds) >= MIN_SEEDS:
            for name, found in ((reference, old), (candidate, new)):
                values = [found[model][seed] for seed in seeds]
                spreads.append(statistics.stdev(values))
                row[name] = {"mean": statistics.fmean(values), "std": spreads[-1]}
            row["gain"] = row[candidate]["mean"] - row[reference]["mean"]
        result["models"][model] = row
    gains = [row["gain"] for row in result["models"].values() if "gain" in row]
    if not gains or len(gains) < len(result["models"]):
        reason = f"not enough finished runs to compare (needs {MIN_SEEDS} shared seeds per model)"
        return {**result, "chosen": reference, "reason": reason}
    gain, spread = statistics.fmean(gains), statistics.fmean(spreads)
    better = min(gains) > 0 and gain > spread
    reason = (
        f"average gain {gain:+.4f} against a spread between seeds of {spread:.4f}; "
        f"{'every model improved' if min(gains) > 0 else 'not every model improved'}"
    )
    changes = _other_changes(runs, candidate, reference, task)
    worse = [name for name, change in changes.items() if change < -spread]
    if better and worse:
        better = False
        reason += f"; but worse on {' and '.join(worse)}"
    chosen = candidate if better else reference
    return {**result, "other_changes": changes, "chosen": chosen, "reason": reason}


def _other_changes(
    runs: Sequence[Mapping[str, Any]], candidate: str, reference: str, only: str | None
) -> dict[str, float]:
    """Average change in validation macro-F1 of the runs that did not decide (seed 42)."""
    scores: dict[tuple[str, str, str], dict[str, float]] = {}
    for run in runs:
        if run["seed"] == DEFAULT_SEED and only in (None, run["task"]):
            key = (run["recipe"]["model_name"], run["task"], run["dataset"])
            scores.setdefault(key, {})[run["recipe"]["recipe"]] = run["best_val_macro_f1"]
    groups: dict[str, list[float]] = {}
    for (_, task, dataset), found in scores.items():
        if (task, dataset) == (only or "classification", "D2"):
            continue
        if {reference, candidate} <= set(found):
            if task == "classification":
                name = "Team 16's classes"
            else:
                name = "attributes" if only is None else "Team 16's attributes"
            groups.setdefault(name, []).append(found[candidate] - found[reference])
    return {name: statistics.fmean(changes) for name, changes in sorted(groups.items())}
