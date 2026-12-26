"""Tests for the loss graph of a training run (no torch needed)."""

from __future__ import annotations

from object_search.training.curves import draw_curves


def history(val_losses: list[float]) -> list[dict[str, float]]:
    scores = [0.2, 0.5, 0.6, 0.4]
    return [
        {
            "epoch": epoch,
            "train_loss": 9.0,  # with label smoothing: not what the graph compares
            "train_loss_plain": 4.0 / epoch,
            "val_loss": loss,
            "selection_score": score,
        }
        for epoch, (loss, score) in enumerate(zip(val_losses, scores, strict=True), start=1)
    ]


def lines(val_losses: list[float]) -> list[dict[str, list[float]]]:
    figure = draw_curves(history(val_losses), "run")
    return [{line.get_label(): list(line.get_ydata()) for line in a.lines} for a in figure.axes]


def test_the_graph_compares_the_losses_and_marks_the_kept_and_overfitting_epochs() -> None:
    loss, score = lines([3.0, 2.0, 2.5, 3.0])

    assert loss["Training loss"] == [4.0, 2.0, 4.0 / 3, 1.0]
    assert loss["Validation loss"] == [3.0, 2.0, 2.5, 3.0]
    assert score["Validation macro-F1"] == [0.2, 0.5, 0.6, 0.4]
    for panel in (loss, score):
        assert "Epoch kept: 3 (0.600)" in panel
        assert "Validation loss up over 10%: epoch 3" in panel


def test_no_overfitting_line_when_validation_loss_does_not_rise() -> None:
    loss, _ = lines([3.0, 2.0, 1.9, 1.9])

    assert not any(label.startswith("Validation loss up") for label in loss)
