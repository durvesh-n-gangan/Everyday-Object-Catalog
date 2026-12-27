"""The report's figures, drawn from `analysis.analyze`'s results. No display is needed."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from object_search.data.captions import object_name

if TYPE_CHECKING:
    from matplotlib.figure import Figure

COLORS = ("#257de0", "#f47230")  # one per model, always in the same order
INK, GRAY, GRID, GOOD, BAD = "#191919", "#666666", "#e6e6e6", "#00875f", "#c4320a"
MODEL_NAMES = {"mobilevit_s": "MobileViT-S", "deit_tiny_patch16_224": "DeiT-Tiny"}
MAX_CONFUSION_CLASSES = 12  # with more, the matrix cannot be read; show the mistakes instead
DATASET_NAMES = {"D1": "Team 16 (D1)", "D2": "all teams (D2)"}


def model_label(model_name: str) -> str:
    return MODEL_NAMES.get(model_name, model_name)


def save_figures(
    summary: Mapping[str, Any], material: Mapping[str, Any], root: Path, output: Path
) -> list[Path]:
    """Every figure whose data is there; returns the files written."""
    classes = material["classes"]
    figures = {"scores": draw_scores(summary)}
    for dataset in ("D1", "D2"):
        found = {
            name: result for (name, where), result in sorted(classes.items()) if where == dataset
        }
        if not found:
            continue
        figures[f"class_f1_{dataset}"] = draw_class_f1(summary, dataset, list(found))
        for name, result in found.items():
            if len(result.space.class_names) <= MAX_CONFUSION_CLASSES:
                figures[f"confusion_{dataset}_{name}"] = draw_confusion(result, name)
            else:
                figures[f"mistakes_{dataset}_{name}"] = draw_mistakes(result, name, root)
    if material["reliability"]:
        figures["reliability"] = draw_reliability(material["reliability"])
    for name, found in material["heatmaps"].items():
        figures[f"heatmaps_{name}"] = draw_heatmaps(found, name, root)
    for name, features in material["features"].items():
        figures[f"features_{name}"] = draw_features(features, name)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, figure in figures.items():
        paths.append(output / f"{name}.png")
        figure.savefig(paths[-1], dpi=120)
    return paths


def draw_scores(summary: Mapping[str, Any]) -> Figure:
    """Macro-F1 of every run: model against model and dataset against dataset."""
    figure = _figure(
        11,
        4.5,
        f"Macro-F1 over classes with {summary['split']} photos ({summary['recipe']} recipe)",
    )
    models = sorted({key.split("|")[0] for key in summary["runs"]})
    for axes, task in zip(
        figure.subplots(1, 2, sharey=True), ("classification", "attributes"), strict=True
    ):
        for i, model in enumerate(models):
            for j, dataset in enumerate(DATASET_NAMES):
                run = summary["runs"].get(f"{model}|{task}|{dataset}")
                if run is None:
                    continue
                x = j + (i - (len(models) - 1) / 2) * 0.36
                label = model_label(model) if j == 0 else None
                axes.bar(x, run["macro_f1"], width=0.33, color=COLORS[i % 2], label=label)
                axes.text(
                    x, run["macro_f1"] + 0.015, f"{run['macro_f1']:.3f}", ha="center", color=INK
                )
        axes.set_xticks(range(len(DATASET_NAMES)), DATASET_NAMES.values())
        axes.set_ylim(0, 1.05)
        title = "Object class" if task == "classification" else "Attributes (average of the groups)"
        _style(axes, title)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower left", ncols=2, frameon=False)
    return figure


def draw_class_f1(
    summary: Mapping[str, Any], dataset: str, models: Sequence[str], limit: int = 20
) -> Figure:
    """The classes with the lowest F1, averaged over the models."""
    scores = {m: summary["runs"][f"{m}|classification|{dataset}"]["class_f1"] for m in models}
    names = scores[models[0]]
    hardest = sorted(names, key=lambda n: (np.mean([scores[m][n] for m in models]), n))[:limit]
    title = f"Hardest classes, {DATASET_NAMES[dataset]}, {summary['split']} photos"
    figure = _figure(9, 1.6 + 0.3 * len(hardest), title)
    axes = figure.subplots()
    rows = np.arange(len(hardest))
    for i, model in enumerate(models):
        values = [scores[model][name] for name in hardest]
        size = 130 if i == 0 else 40  # equal scores: the second dot sits inside the first
        axes.scatter(values, rows, s=size, color=COLORS[i % 2], label=model_label(model), zorder=3)
    axes.set_yticks(rows, [object_name(name) for name in hardest])
    axes.invert_yaxis()
    axes.set_xlim(-0.03, 1.03)
    _style(axes, "F1 per class (higher is better)", grid="x")
    figure.legend(loc="outside lower left", ncols=2, frameon=False)
    return figure


def draw_confusion(found: Any, model: str) -> Figure:
    names = list(found.space.class_names)
    counts = np.zeros((len(names), len(names)), dtype=int)
    for true, guess in zip(found.targets, found.guesses, strict=True):
        counts[names.index(true), names.index(guess)] += 1
    figure = _figure(8, 7, f"{model_label(model)}: true class against guessed class")
    axes = figure.subplots()
    share = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    axes.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(counts), strict=True):
        ink = "white" if share[i, j] > 0.55 else INK
        axes.text(j, i, counts[i, j], ha="center", va="center", color=ink)
    labels = [object_name(name) for name in names]
    axes.set_xticks(range(len(names)), labels, rotation=40, ha="right")
    axes.set_yticks(range(len(names)), labels)
    axes.set_xlabel("Guessed class", color=GRAY)
    axes.set_ylabel("True class", color=GRAY)
    axes.tick_params(length=0)
    axes.spines[:].set_visible(False)
    return figure


def draw_mistakes(found: Any, model: str, root: Path, limit: int = 18) -> Figure:
    """One photo of each object the model never got right, the most confident mistakes first."""
    from scipy.special import softmax

    confidence = softmax(found.class_logits, axis=1).max(1)
    photos = found.photos.assign(ok=found.correct, guess=found.guesses, confidence=confidence)
    never = photos.groupby("instance_id")["ok"].transform("any").eq(False)
    wrong = photos[never].sort_values("confidence", ascending=False, kind="stable")
    wrong = wrong.drop_duplicates("instance_id")
    captions = [
        f"{object_name(row.class_label)}\nguessed {object_name(row.guess)} ({row.confidence:.0%})"
        for row in wrong.head(limit).itertuples()
    ]
    title = f"{model_label(model)}: {len(wrong)} objects never recognized, most confident first"
    return draw_gallery([root / path for path in wrong["image_path"][:limit]], captions, title)


def draw_gallery(
    paths: Sequence[Path],
    captions: Sequence[str],
    title: str,
    good: Sequence[bool] | None = None,
    columns: int = 6,
) -> Figure:
    """Photos in a grid. With `good`, a green or red frame says whether each one is right."""
    from PIL import Image

    rows = max(1, -(-len(paths) // columns))
    figure = _figure(2.1 * columns, 0.7 + 2.5 * rows, title)
    grid = np.atleast_1d(figure.subplots(rows, columns)).ravel()
    for axes in grid:
        axes.set_xticks([])
        axes.set_yticks([])
        axes.spines[:].set_visible(False)
    for i, (axes, path) in enumerate(zip(grid, paths, strict=False)):
        with Image.open(path) as photo:
            axes.imshow(photo.convert("RGB"))
        axes.set_title(captions[i], fontsize=9, color=INK)
        if good is not None:
            axes.spines[:].set_visible(True)
            axes.spines[:].set(color=GOOD if good[i] else BAD, linewidth=3)
    return figure


def draw_heatmaps(found: Mapping[str, Any], model: str, root: Path, columns: int = 6) -> Figure:
    """Photos above the same photos with the parts that decided the guess marked in red."""
    from PIL import Image

    photos = list(found["photos"].itertuples())
    rows = -(-len(photos) // columns)
    title = f"{model_label(model)}: which parts of the photo decided the guess (Grad-CAM)"
    figure = _figure(2.1 * columns, 0.7 + 4.7 * rows, title)
    grid = np.reshape(figure.subplots(2 * rows, columns), (2 * rows, columns))
    for axes in grid.flat:
        axes.set_xticks([])
        axes.set_yticks([])
        axes.spines[:].set_visible(False)
    for i, (row, heat) in enumerate(zip(photos, found["maps"], strict=True)):
        above, below = grid[2 * (i // columns) : 2 * (i // columns) + 2, i % columns]
        with Image.open(root / row.image_path) as opened:
            photo = np.asarray(opened.convert("RGB"))
        edges = (0, photo.shape[1], photo.shape[0], 0)
        above.imshow(photo, extent=edges)
        below.imshow(photo.mean(2), cmap="gray", vmin=0, vmax=255, extent=edges)
        below.imshow(
            heat,
            cmap="Reds",
            vmin=0,
            vmax=1,
            alpha=0.8 * heat,
            extent=edges,
            interpolation="bilinear",
        )
        answer = "right" if row.ok else f"guessed {object_name(row.guess)}"
        above.set_title(f"{object_name(row.class_label)}\n{answer}", fontsize=9, color=INK)
        above.spines[:].set_visible(True)
        above.spines[:].set(color=GOOD if row.ok else BAD, linewidth=3)
    return figure


def draw_reliability(bins: Mapping[str, Mapping[str, Sequence[tuple]]]) -> Figure:
    figure = _figure(
        5.2 * len(bins), 4.8, "Does the confidence match how often the model is right?"
    )
    for axes, (model, found) in zip(
        np.atleast_1d(figure.subplots(1, len(bins))), sorted(bins.items()), strict=True
    ):
        axes.plot([0, 1], [0, 1], color=GRAY, linestyle="--", linewidth=1.2, label="Perfect match")
        for color, (name, points) in zip(COLORS, found.items(), strict=True):
            x, y = [p[0] for p in points], [p[1] for p in points]
            label = f"{name.capitalize()} temperature scaling"
            axes.plot(x, y, color=color, marker="o", linewidth=2, label=label)
        axes.set_xlim(0, 1)
        axes.set_ylim(0, 1.02)
        axes.set_xlabel("Confidence", color=GRAY)
        axes.set_ylabel("Share right", color=GRAY)
        _style(axes, model_label(model))
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower left", ncols=3, frameon=False)
    return figure


def draw_features(features: Mapping[str, Any], model: str) -> Figure:
    """t-SNE of the features behind the class head; each group is named where it lies."""
    from matplotlib import colormaps
    from sklearn.manifold import TSNE

    vectors, labels = features["features"], features["labels"]
    perplexity = min(30.0, max(2.0, (len(vectors) - 1) / 4))
    points = TSNE(perplexity=perplexity, init="pca", random_state=42).fit_transform(vectors)
    figure = _figure(8.5, 7, f"{model_label(model)}: photos of the most common classes (t-SNE)")
    axes = figure.subplots()
    for i, name in enumerate(sorted(set(labels))):
        group = points[labels == name]
        axes.scatter(*group.T, s=16, color=colormaps["tab10"](i), alpha=0.75)
        box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2}
        center = np.median(group, axis=0)
        axes.text(*center, object_name(name), ha="center", color=INK, weight="bold", bbox=box)
    axes.set_xticks([])
    axes.set_yticks([])
    axes.spines[:].set_visible(False)
    return figure


def _figure(width: float, height: float, title: str) -> Figure:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width, height), layout="constrained")
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    return figure


def _style(axes: Any, title: str, grid: str = "y") -> None:
    axes.set_title(title, loc="left", color=INK, fontsize=11)
    axes.grid(axis=grid, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.tick_params(length=0, colors=GRAY)
