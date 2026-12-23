"""The training loop: warmup + cosine, mixed precision on CUDA, early stopping and resume.

After every epoch the full training state is saved, so an interrupted run continues from its
last finished epoch and ends with the same result as an uninterrupted one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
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
from object_search.models.factory import split_parameters
from object_search.training.losses import task_loss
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
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> FitResult:
    """Train and return the best epoch's weights. `train_loader` must have its own generator."""
    import torch

    model = model.to(device)
    backbone, head = split_parameters(model, task)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": recipe.backbone_lr}, {"params": head, "lr": recipe.head_lr}],
        weight_decay=recipe.weight_decay,
    )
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
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        stopper = EarlyStopping(**state["stopper"])
        history, best_state = state["history"], state["best_state"]
        _restore_rng(state["rng"], train_loader.generator)

    for epoch in range(len(history) + 1, recipe.max_epochs + 1):
        if stopper.should_stop:
            break
        train_loss = _train_epoch(
            model, train_loader, optimizer, scheduler, scaler, recipe, task, device, amp
        )
        outputs, targets = predict(model, val_loader, device, amp)
        val_loss = task_loss(
            task, outputs[CLASS_OUTPUT] if task == "classification" else outputs, targets
        ).item()
        metrics = score(task, space, *as_indices(outputs, targets))
        epoch_score = selection_score(task, metrics)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": scheduler.get_last_lr()[0],
                "selection_score": epoch_score,
                "val_metrics": metrics,
            }
        )
        if stopper.update(epoch, epoch_score):
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
                "rng": _rng_state(train_loader.generator),
            },
        )
        log(
            f"epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f} | "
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
    recipe: Recipe,
    task: str,
    device: str,
    amp: bool,
) -> float:
    import torch

    model.train()
    total = 0.0
    for photos, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=amp):
            outputs = model(photos.to(device))
            loss = task_loss(task, outputs, targets.to(device), recipe.label_smoothing)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.clip_norm)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:  # it drops only when the step was skipped
            scheduler.step()
        total += loss.item()
    mean = total / len(loader)
    if not math.isfinite(mean):
        raise FloatingPointError(f"training loss became {mean}; lower the learning rate")
    return mean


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
