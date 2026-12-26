"""The graph of one training run: training against validation loss, and macro-F1, per epoch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from object_search.training.recipe import OVERFIT_RISE, overfit_epoch

if TYPE_CHECKING:
    from matplotlib.figure import Figure

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, GRAY, GRID = "#191919", "#666666", "#e6e6e6"


def draw_curves(history: Sequence[Mapping[str, Any]], title: str) -> Figure:
    """Both losses are drawn without label smoothing, so that their trends can be compared.

    Training loss is still measured on augmented photos while the model is changing. Lines mark the
    epoch whose weights are kept and, if there is one, where validation loss rose too far.
    """
    from matplotlib.figure import Figure  # not pyplot: it needs no display and keeps no state
    from matplotlib.ticker import MaxNLocator

    epochs = [entry["epoch"] for entry in history]
    val_losses = [entry["val_loss"] for entry in history]
    scores = [entry["selection_score"] for entry in history]
    kept = epochs[scores.index(max(scores))]
    overfit = overfit_epoch(val_losses)

    figure = Figure(figsize=(12, 5), layout="constrained")
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    loss_axes, score_axes = figure.subplots(1, 2)
    line = {"linewidth": 2, "marker": "o", "markersize": 5}
    train_losses = [entry["train_loss_plain"] for entry in history]
    loss_axes.plot(epochs, train_losses, color=BLUE, label="Training loss", **line)
    loss_axes.plot(epochs, val_losses, color=ORANGE, label="Validation loss", **line)
    loss_axes.set_title("Loss (lower is better)", loc="left", color=INK)
    score_axes.plot(epochs, scores, color=GREEN, label="Validation macro-F1", **line)
    score_axes.set_title("Macro-F1 (higher is better)", loc="left", color=INK)
    score_axes.set_ylim(0, 1)
    for axes in (loss_axes, score_axes):
        axes.axvline(
            kept, color=INK, linewidth=1.2, label=f"Epoch kept: {kept} ({max(scores):.3f})"
        )
        if overfit is not None:
            label = f"Validation loss up over {OVERFIT_RISE:.0%}: epoch {overfit}"
            axes.axvline(overfit, color=GRAY, linewidth=1.4, linestyle="--", label=label)
        axes.set_xlabel("Epoch", color=GRAY)
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.grid(axis="y", color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.spines[["top", "right", "left"]].set_visible(False)
        axes.tick_params(length=0, colors=GRAY)
    loss_axes.set_ylim(bottom=0)
    keys = [*loss_axes.lines, score_axes.lines[0]]  # both panels share the marker lines
    figure.legend(handles=keys, loc="outside lower left", ncols=5, frameon=False, labelcolor=INK)
    return figure
