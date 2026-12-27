"""Evaluate one recipe's finished runs together: the tables and figures of the report.

Validation results are for choosing and explaining. The test photos are for one final number, so
the command refuses to repeat a test analysis unless told to.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from sklearn.metrics import f1_score

from object_search.data.contracts import team_numbers
from object_search.data.dataset import PhotoDataset, make_loader
from object_search.data.label_space import (
    D1_TEAM,
    LabelSpace,
    load_table,
    select_dataset,
)
from object_search.evaluation.calibration import expected_calibration_error, fit_temperature
from object_search.evaluation.latency import measure_latency
from object_search.evaluation.objects import object_level
from object_search.evaluation.predict import (
    CLASS_OUTPUT,
    as_indices,
    predict,
    score,
    selection_score,
)
from object_search.evaluation.stats import mcnemar, seed_summary
from object_search.training.recipe import DEFAULT_SEED

CONFUSIONS = 12
HEATMAPS = 6  # photos per model: this many right and this many wrong
SIZE_GROUPS = {"many": 100, "medium": 20, "few": 0}  # at least this many training photos


@dataclass(frozen=True)
class Predictions:
    """One run's outputs for a set of photos."""

    photos: pd.DataFrame
    space: LabelSpace
    logits: Mapping[str, np.ndarray]
    metrics: Mapping[str, Any]

    @property
    def class_logits(self) -> np.ndarray:
        return self.logits[CLASS_OUTPUT]

    @property
    def guesses(self) -> np.ndarray:
        return np.array(self.space.class_names, dtype=object)[self.class_logits.argmax(1)]

    @property
    def targets(self) -> np.ndarray:
        return self.photos["class_label"].to_numpy(dtype=object)

    @property
    def correct(self) -> np.ndarray:
        return self.guesses == self.targets


class LoadedRun:
    """A finished run's model, ready to predict any photos whose classes it knows."""

    def __init__(self, root: Path, checkpoint: Path, device: str) -> None:
        from object_search.features.transforms import build_transform
        from object_search.models.checkpoint import label_space_of, load_model

        self.model, saved = load_model(checkpoint)
        self.model.to(device)
        self.config = saved["config"]
        self.task = self.config["task"]
        self.space = label_space_of(self.config)
        self._root, self._device = root, device
        self._transform = build_transform(
            self.config["model_name"], False, self.config["input_size"]
        )

    def loader(self, photos: pd.DataFrame) -> Any:
        data = PhotoDataset(photos, self._root, self.task, self.space, self._transform)
        return make_loader(data, batch_size=64)

    def predict(self, photos: pd.DataFrame) -> Predictions:
        amp = self._device != "cpu"
        outputs, targets = predict(self.model, self.loader(photos), self._device, amp=amp)
        metrics = score(self.task, self.space, *as_indices(outputs, targets))
        logits = {name: values.numpy() for name, values in outputs.items()}
        return Predictions(photos.reset_index(drop=True), self.space, logits, metrics)

    def features(self, photos: pd.DataFrame) -> np.ndarray:
        """What the class head sees: the input of its last layer."""
        import torch

        parts = []
        with torch.inference_mode():
            for batch, _ in self.loader(photos):
                hidden = self.model.forward_features(batch.to(self._device))
                parts.append(self.model.forward_head(hidden, pre_logits=True).float().cpu())
        return torch.cat(parts).numpy()

    def heatmaps(self, photos: pd.DataFrame) -> np.ndarray:
        from object_search.evaluation.heatmap import class_heatmaps

        parts = [
            class_heatmaps(self.model, batch.to(self._device)) for batch, _ in self.loader(photos)
        ]
        return np.concatenate(parts)

    def cpu_latency(self) -> dict[str, float | int]:
        """Time for one photo on the CPU, as a search page would use it."""
        import torch

        photo = torch.zeros(1, 3, self.config["input_size"], self.config["input_size"])
        model = self.model.to("cpu")
        with torch.inference_mode():
            result = measure_latency(lambda: model(photo), warmup=3, repeats=20)
        self.model.to(self._device)
        return result


def analyze(
    root: Path,
    checkpoints: Path,
    runs: Sequence[Mapping[str, Any]],
    recipe: str,
    version: str,
    split: str,
    device: str,
    attribute_recipe: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(numbers for JSON, material for the figures) for one recipe's seed-42 runs.

    The attribute runs come from `attribute_recipe`, or from `recipe` when that is not given.
    """
    recipes = {"classification": recipe, "attributes": attribute_recipe or recipe}
    table = load_table(root, version)
    chosen = [
        r for r in runs if r["recipe"]["recipe"] == recipes[r["task"]] and r["seed"] == DEFAULT_SEED
    ]
    label = " and ".join(dict.fromkeys(recipes.values()))
    if not chosen:
        raise ValueError(f"no finished {label} runs with seed {DEFAULT_SEED}")
    if len(set(recipes.values())) > 1:
        label = f"{recipe} for classes, {attribute_recipe} for attributes"
    summary: dict[str, Any] = {"recipe": label, "split": split, "runs": {}, "transfer": {}}
    material: dict[str, Any] = {"classes": {}, "features": {}, "reliability": {}, "heatmaps": {}}
    both: dict[tuple[str, str], list[Predictions]] = {}
    for run in chosen:
        model_name, task, dataset = run["recipe"]["model_name"], run["task"], run["dataset"]
        loaded = LoadedRun(root, checkpoints / f"{run['run_name']}.pth", device)
        rows = select_dataset(table, dataset)
        photos = rows[rows["split"] == split]
        found = loaded.predict(photos)
        both.setdefault((task, dataset), []).append(found)
        entry = {
            "metrics": found.metrics,
            "macro_f1": selection_score(task, found.metrics),
            "best_epoch": run["best_epoch"],
            "epochs_run": run["epochs_run"],
            "cpu_latency": loaded.cpu_latency(),
        }
        if task == "classification":
            entry["objects"] = object_level(list(found.photos["instance_id"]), list(found.correct))
            entry["class_f1"] = class_f1(found)
            entry["f1_by_size"] = f1_by_size(entry["class_f1"], rows)
            entry["confusions"] = confusions(found)
            material["classes"][model_name, dataset] = found
            summary["transfer"].update(_transfer(loaded, table, split, model_name, dataset))
            if dataset == "D2":
                entry["calibration"], bins = _calibration(loaded, rows, found, split)
                material["reliability"][model_name] = bins
                material["features"][model_name] = _common_features(loaded, found)
                material["heatmaps"][model_name] = _heatmaps(loaded, found)
        summary["runs"][f"{model_name}|{task}|{dataset}"] = entry
    summary["both_models"] = {
        "|".join(key): both_models(key[0], found)
        for key, found in both.items()
        if len(found) == 2 and found[0].logits
    }
    summary["seeds"] = {
        f"{model}|{task}": found
        for task, name in recipes.items()
        for model, found in _seeds(runs, name, task).items()
    }
    summary["model_vs_model"] = {
        dataset: comparison
        for dataset in ("D1", "D2")
        if (comparison := _model_vs_model(material["classes"], dataset))
    }
    return summary, material


def class_f1(found: Predictions) -> dict[str, float]:
    """F1 of every class that has photos here."""
    names = sorted(set(found.targets))
    scores = f1_score(found.targets, found.guesses, labels=names, average=None, zero_division=0)
    return dict(zip(names, map(float, scores), strict=True))


def f1_by_size(scores: Mapping[str, float], rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """The mean F1 of classes with many, some and few training photos."""
    counts = rows.loc[rows["split"] == "train", "class_label"].value_counts()
    groups: dict[str, list[float]] = {name: [] for name in SIZE_GROUPS}
    for label, value in scores.items():
        size = next(n for n, least in SIZE_GROUPS.items() if counts.get(label, 0) >= least)
        groups[size].append(value)
    return {
        name: {"classes": len(values), "f1": float(np.mean(values))}
        for name, values in groups.items()
        if values
    }


def both_models(task: str, found: Sequence[Predictions]) -> dict[str, Any]:
    """The models' average probability as one prediction, on the same photos."""
    space = found[0].space
    if any(other.space != space for other in found):
        raise ValueError("the models do not predict the same labels")
    averages = {
        name: np.logaddexp.reduce([log_softmax(f.logits[name], axis=1) for f in found])
        for name in found[0].logits
    }
    photos = found[0].photos
    if task == "classification":
        targets = {CLASS_OUTPUT: space.class_targets(list(photos["class_label"]))}
    else:
        columns = zip(*map(space.attribute_targets, photos["attributes"]), strict=True)
        targets = dict(zip(space.attributes, columns, strict=True))
    guesses = {name: values.argmax(1).tolist() for name, values in averages.items()}
    metrics = score(task, space, guesses, targets)
    return {"metrics": metrics, "macro_f1": selection_score(task, metrics)}


def confusions(found: Predictions, limit: int = CONFUSIONS) -> list[dict[str, Any]]:
    """The most frequent mistakes: true class, guessed class and how many photos."""
    wrong = Counter(
        (t, g)
        for t, g, ok in zip(found.targets, found.guesses, found.correct, strict=True)
        if not ok
    )
    ranked = sorted(wrong.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return [{"true": t, "guessed": g, "photos": n} for (t, g), n in ranked]


def object_halves(instance_ids: Sequence[str], seed: int = DEFAULT_SEED) -> np.ndarray:
    """True for the photos of a random half of the objects; no object is in both halves."""
    objects = np.unique(np.asarray(instance_ids, dtype=str))
    first = np.random.default_rng(seed).permutation(objects)[: len(objects) // 2]
    return np.isin(np.asarray(instance_ids, dtype=str), first)


def reliability(probabilities: np.ndarray, targets: np.ndarray, bins: int = 10) -> list[tuple]:
    """(mean confidence, share right, photos) for every confidence bin that has photos."""
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == targets
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return [
        (
            float(confidence[index == i].mean()),
            float(correct[index == i].mean()),
            int((index == i).sum()),
        )
        for i in range(bins)
        if (index == i).any()
    ]


def _calibration(
    loaded: LoadedRun, rows: pd.DataFrame, found: Predictions, split: str
) -> tuple[dict[str, float], dict[str, list[tuple]]]:
    """Fit the temperature on validation objects and judge it on photos it never saw."""
    targets = np.array(found.space.class_targets(list(found.targets)))
    if split == "val":
        fit = object_halves(found.photos["instance_id"])
        fit_logits, fit_targets = found.class_logits[fit], targets[fit]
        logits, targets = found.class_logits[~fit], targets[~fit]
    else:
        val = loaded.predict(rows[rows["split"] == "val"])
        fit_logits = val.class_logits
        fit_targets = np.array(val.space.class_targets(list(val.targets)))
        logits = found.class_logits
    temperature = fit_temperature(fit_logits, fit_targets)
    raw, scaled = softmax(logits, axis=1), softmax(logits / temperature, axis=1)
    numbers = {
        "temperature": temperature,
        "ece_before": expected_calibration_error(raw, targets),
        "ece_after": expected_calibration_error(scaled, targets),
    }
    return numbers, {"before": reliability(raw, targets), "after": reliability(scaled, targets)}


def _transfer(
    loaded: LoadedRun, table: pd.DataFrame, split: str, model_name: str, dataset: str
) -> dict[str, dict[str, float]]:
    """How a model does on Team 16's photos and on the other teams' photos of classes it knows."""
    photos = table[(table["split"] == split) & table["class_label"].isin(loaded.space.class_names)]
    ours = team_numbers(photos["image_path"]) == D1_TEAM
    results = {}
    for where, rows in (("team16", photos[ours]), ("other_teams", photos[~ours])):
        if rows.empty:
            continue
        found = loaded.predict(rows)
        # Average over the classes in these photos, so that both columns mean the same thing.
        names = sorted(set(found.targets))
        macro = f1_score(
            found.targets, found.guesses, labels=names, average="macro", zero_division=0
        )
        results[f"{model_name}|{dataset}|{where}"] = {
            "photos": len(rows),
            "accuracy": float(found.correct.mean()),
            "macro_f1": float(macro),
        }
    return results


def _model_vs_model(
    classes: Mapping[tuple[str, str], Predictions], dataset: str
) -> dict[str, Any] | None:
    models = sorted(name for name, where in classes if where == dataset)
    if len(models) != 2:
        return None
    a, b = (classes[name, dataset] for name in models)
    return {"a": models[0], "b": models[1], **mcnemar(list(a.correct), list(b.correct))}


def _seeds(runs: Sequence[Mapping[str, Any]], recipe: str, task: str) -> dict[str, Any]:
    """Validation macro-F1 over the seeds that were trained, per model (D2)."""
    from object_search.training.compare import seed_scores

    scores = seed_scores(runs, task).get(recipe, {})
    return {m: seed_summary(list(s.values())) for m, s in sorted(scores.items()) if len(s) > 1}


def _common_features(loaded: LoadedRun, found: Predictions, classes: int = 8) -> dict[str, Any]:
    common = found.photos["class_label"].value_counts().index[:classes]
    photos = found.photos[found.photos["class_label"].isin(common)]
    return {"labels": photos["class_label"].to_numpy(), "features": loaded.features(photos)}


def _heatmaps(loaded: LoadedRun, found: Predictions, count: int = HEATMAPS) -> dict[str, Any]:
    """Where the model looked, for photos drawn at random among its right and wrong answers."""
    random = np.random.default_rng(DEFAULT_SEED)
    rows = []
    for group in (np.flatnonzero(found.correct), np.flatnonzero(~found.correct)):
        rows.extend(sorted(random.permutation(group)[:count]))
    photos = found.photos.iloc[rows].assign(guess=found.guesses[rows], ok=found.correct[rows])
    return {"photos": photos, "maps": loaded.heatmaps(photos)}
