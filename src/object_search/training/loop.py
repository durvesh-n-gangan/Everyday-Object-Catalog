"""The training loop: warmup + cosine, mixed precision on CUDA, early stopping and resume.

After every epoch the full training state is saved, so an interrupted run continues from its
last finished epoch and ends with the same result as an uninterrupted one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from object_search.data.label_space import LabelSpace
from object_search.evaluation.predict import (
    CLASS_OUTPUT,
    as_indices,
    predict,
    score,
    selection_score,
)
from object_search.models.checkpoint import read_file, save_file
from object_search.models.factory import parameter_groups
from object_search.training.losses import shift_logits, task_loss
from object_search.training.recipe import EarlyStopping, Recipe, lr_factor


@dataclass(frozen=True)
class FitResult:
    best_state: Mapping[str, Any]
    best_epoch: int
    best_score: float
    history: list[dict[str, Any]]


def fit(
    model: Any,
    train_loader: Any,
    val_loader: Any,
    *,
    recipe: Recipe,
    task: str,
    space: LabelSpace,
    device: str,
    state_path: Path,
    config: Mapping[str, Any],
    weights: Mapping[str, Sequence[float]] | None = None,
    offsets: Mapping[str, Sequence[float]] | None = None,
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> FitResult:
    """Train and return the best epoch's weights. `train_loader` must have its own generator.

    `weights` and `offsets` (per output, one per label) change only what training minimizes. Both
    recorded plain losses leave them out, so that runs with different recipes can be compared.
    """
    import torch

    model = model.to(device)
    smoothing = recipe.label_smoothing if task == "classification" else recipe.attribute_smoothing

    def training_loss(outputs: Any, targets: Any) -> Any:
        if label_offsets is not None:
            outputs = shift_logits(outputs, label_offsets)
        return task_loss(task, outputs, targets, smoothing, loss_weights)

    def on_device(values: Mapping[str, Sequence[float]] | None) -> dict[str, Any] | None:
        return values and {name: torch.tensor(v, device=device) for name, v in values.items()}

    loss_weights, label_offsets = on_device(weights), on_device(offsets)
    optimizer = torch.optim.AdamW(
        parameter_groups(
            model,
            task,
            backbone_lr=recipe.backbone_lr,
            head_lr=recipe.head_lr,
            weight_decay=recipe.weight_decay,
            layer_decay=recipe.layer_decay,
        )
    )
    average = WeightAverage(model, recipe.ema_decay) if recipe.ema_decay else None
    warmup_steps = len(train_loader)
    total_steps = recipe.max_epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, warmup_steps, total_steps)
    )
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    stopper = EarlyStopping(recipe.patience)
    history: list[dict[str, Any]] = []
    best_state: dict[str, Any] = {}

    if resume:
        state = read_file(state_path)
        if state["config"] != dict(config):
            changed = [k for k in config if state["config"].get(k) != config[k]]
            raise ValueError(f"cannot resume {state_path}: the run's settings changed: {changed}")
        if any("train_loss_plain" not in entry for entry in state["history"]):
            raise ValueError(f"cannot resume {state_path}: older training code; use --overwrite")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        stopper = EarlyStopping(**state["stopper"])
        history, best_state = state["history"], state["best_state"]
        if average is not None:
            average.load_state_dict(state["average"])
        _restore_rng(state["rng"], train_loader.generator)

    judged = model if average is None else average.model  # the weights that are scored and kept
    for epoch in range(len(history) + 1, recipe.max_epochs + 1):
        if stopper.should_stop:
            break
        train_loss, train_loss_plain = _train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            training_loss,
            recipe.clip_norm,
            task,
            device,
            amp,
            average,
        )
        outputs, targets = predict(judged, val_loader, device, amp)
        val_loss = task_loss(
            task, outputs[CLASS_OUTPUT] if task == "classification" else outputs, targets
        ).item()
        metrics = score(task, space, *as_indices(outputs, targets))
        epoch_score = selection_score(task, metrics)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,  # what training minimizes
                "train_loss_plain": train_loss_plain,  # the unchanged loss, as in val_loss
                "val_loss": val_loss,
                "lr": max(scheduler.get_last_lr()[:-1]),  # the backbone's; the last is the head's
                "selection_score": epoch_score,
                "val_metrics": metrics,
            }
        )
        if stopper.update(epoch, epoch_score, val_loss):
            best_state = {k: v.detach().cpu().clone() for k, v in judged.state_dict().items()}
        save_file(
            state_path,
            {
                "config": dict(config),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "stopper": asdict(stopper),
                "history": history,
                "best_state": best_state,
                "average": None if average is None else average.state_dict(),
                "rng": _rng_state(train_loader.generator),
            },
        )
        log(
            f"epoch {epoch:2d} | train {train_loss_plain:.4f} | val {val_loss:.4f} | "
            f"macro-F1 {epoch_score:.4f} (best {stopper.best_score:.4f}, "
            f"epoch {stopper.best_epoch})"
        )
    return FitResult(best_state, stopper.best_epoch, stopper.best_score, history)


def _train_epoch(
    model: Any,
    loader: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    training_loss: Callable[[Any, Any], Any],
    clip_norm: float,
    task: str,
    device: str,
    amp: bool,
    average: WeightAverage | None = None,
) -> tuple[float, float]:
    """The mean loss over the batches: as minimized, and as the plain cross-entropy."""
    import torch

    model.train()
    total = plain = 0.0
    for photos, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=amp):
            outputs = model(photos.to(device))
            targets = targets.to(device)
            loss = training_loss(outputs, targets)
            with torch.no_grad():
                plain += task_loss(task, outputs, targets).item()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:  # it drops only when the step was skipped
            scheduler.step()
            if average is not None:
                average.update(model)
        total += loss.item()
    mean = total / len(loader)
    if not math.isfinite(mean):
        raise FloatingPointError(f"training loss became {mean}; lower the learning rate")
    return mean, plain / len(loader)


class WeightAverage:
    """A running (exponential) average of the weights, which is steadier than the last step's."""

    def __init__(self, model: Any, decay: float) -> None:
        from timm.utils import ModelEmaV3

        # The warmup lets the average forget the untrained head quickly in short runs.
        self._ema = ModelEmaV3(model, decay=decay, use_warmup=True)
        self._steps = 0

    @property
    def model(self) -> Any:
        return self._ema.module

    def update(self, model: Any) -> None:
        self._steps += 1
        self._ema.update(model, step=self._steps)

    def state_dict(self) -> dict[str, Any]:
        return {"steps": self._steps, "model": self.model.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._steps = state["steps"]
        self.model.load_state_dict(state["model"])


def _rng_state(generator: Any) -> dict[str, Any]:
    import torch

    return {
        "torch": torch.get_rng_state(),
        "loader": generator.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state: Mapping[str, Any], generator: Any) -> None:
    import torch

    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
