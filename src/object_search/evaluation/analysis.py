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
from scipy.special import softmax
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
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(numbers for JSON, material for the figures) for one recipe's seed-42 runs."""
    table = load_table(root, version)
    chosen = [r for r in runs if r["recipe"]["recipe"] == recipe and r["seed"] == DEFAULT_SEED]
    if not chosen:
        raise ValueError(f"no finished {recipe} runs with seed {DEFAULT_SEED}")
    summary: dict[str, Any] = {"recipe": recipe, "split": split, "runs": {}, "transfer": {}}
    material: dict[str, Any] = {"classes": {}, "features": {}, "reliability": {}}
    for run in chosen:
        model_name, task, dataset = run["recipe"]["model_name"], run["task"], run["dataset"]
        loaded = LoadedRun(root, checkpoints / f"{run['run_name']}.pth", device)
        rows = select_dataset(table, dataset)
        photos = rows[rows["split"] == split]
        found = loaded.predict(photos)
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
            entry["confusions"] = confusions(found)
            material["classes"][model_name, dataset] = found
            summary["transfer"].update(_transfer(loaded, table, split, model_name, dataset))
            if dataset == "D2":
                entry["calibration"], bins = _calibration(loaded, rows, found, split)
                material["reliability"][model_name] = bins
                material["features"][model_name] = _common_features(loaded, found)
        summary["runs"][f"{model_name}|{task}|{dataset}"] = entry
    summary["seeds"] = _seeds(runs, recipe)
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


def _seeds(runs: Sequence[Mapping[str, Any]], recipe: str) -> dict[str, Any]:
    """Validation macro-F1 over the seeds that were trained, per model (D2 classes)."""
    from object_search.training.compare import seed_scores

    scores = seed_scores(runs).get(recipe, {})
    return {m: seed_summary(list(s.values())) for m, s in sorted(scores.items()) if len(s) > 1}


def _common_features(loaded: LoadedRun, found: Predictions, classes: int = 8) -> dict[str, Any]:
    common = found.photos["class_label"].value_counts().index[:classes]
    photos = found.photos[found.photos["class_label"].isin(common)]
    return {"labels": photos["class_label"].to_numpy(), "features": loaded.features(photos)}
