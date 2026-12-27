"""Training settings and the rules that need no deep-learning library.

Recipes are TOML files in `configs/train/`; every setting must be written out there.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_SEED = 42
BASELINE = "baseline"
WARMUP_START = 0.01
OVERFIT_RISE = 0.10  # validation loss this far above its lowest value is a sign of overfitting


@dataclass(frozen=True)
class Recipe:
    recipe: str  # its name; part of the run name unless it is the baseline
    model_name: str
    input_size: int
    batch_size: int
    max_epochs: int
    patience: int
    head_lr: float
    backbone_lr: float
    weight_decay: float
    label_smoothing: float  # for the class task
    attribute_smoothing: float  # the same for the attribute task; 0 = off
    class_weight_power: float  # a label with n photos weighs 1 / n ** power; 0 = all the same
    logit_adjustment: float  # a head start for common labels, in training only; 0 = none
    clip_norm: float
    augment: str  # one of features.transforms.AUGMENTATIONS
    layer_decay: float  # each earlier layer learns this much slower; 1 = all at backbone_lr
    ema_decay: float  # keep a running average of the weights; 0 = off

    def __post_init__(self) -> None:
        for name in ("input_size", "batch_size", "max_epochs", "patience"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
        for name in ("head_lr", "backbone_lr", "clip_norm"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be above 0, got {getattr(self, name)!r}")
        if self.weight_decay < 0 or not 0 <= self.label_smoothing < 1:
            raise ValueError("weight_decay must be >= 0 and label_smoothing in [0, 1)")
        if not 0 <= self.attribute_smoothing < 1 or not 0 <= self.class_weight_power <= 1:
            raise ValueError("attribute_smoothing must be in [0, 1), class_weight_power in [0, 1]")
        if not 0 <= self.logit_adjustment <= 1:
            raise ValueError("logit_adjustment must be in [0, 1]")
        if not 0 < self.layer_decay <= 1 or not 0 <= self.ema_decay < 1:
            raise ValueError("layer_decay must be in (0, 1] and ema_decay in [0, 1)")
        if not self.recipe.isidentifier():
            raise ValueError(f"recipe must be one plain word, got {self.recipe!r}")


def load_recipe(path: Path) -> Recipe:
    settings = tomllib.loads(path.read_text(encoding="utf-8"))
    expected = {field.name for field in fields(Recipe)}
    if set(settings) != expected:
        raise ValueError(
            f"{path}: missing settings {sorted(expected - set(settings))}, "
            f"unknown settings {sorted(set(settings) - expected)}"
        )
    return Recipe(**settings)


def label_weights(counts: Sequence[int], power: float) -> list[float]:
    """How much a mistake on each label costs: more for labels with few photos, 1 on average.

    Power 1 makes every label count the same in total, which is unstable when a label has only a
    handful of photos. Power 0.5 (the square root) lies halfway.
    """
    raw = [max(1, count) ** -power for count in counts]
    return [value * len(raw) / sum(raw) for value in raw]


def logit_offsets(counts: Sequence[int], strength: float) -> list[float]:
    """What training adds to each label's score: `strength` x log(share of the photos).

    Common labels get a head start that disappears when the model is used, so the model must learn
    to score rare labels higher by itself ("logit adjustment", Menon et al., 2021).
    """
    total = sum(max(1, count) for count in counts)
    return [strength * math.log(max(1, count) / total) for count in counts]


def run_name(
    model_name: str, task: str, dataset: str, version: str, seed: int, recipe: str = BASELINE
) -> str:
    """The version and recipe are in the name, so one run never replaces another's checkpoint."""
    suffix = "" if recipe == BASELINE else f"_{recipe}"
    suffix += "" if seed == DEFAULT_SEED else f"_seed{seed}"
    return f"M2_{model_name}_{task}_{dataset}_{version}{suffix}"


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Multiplier on the learning rate: linear warmup to 1, then cosine decay to 0."""
    if step < warmup_steps:
        return WARMUP_START + (1 - WARMUP_START) * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@dataclass
class EarlyStopping:
    """Remembers the best epoch and stops after `patience` epochs without any progress.

    The best epoch is the one with the highest score. A new lowest validation loss is progress too:
    the score is noisy, and a run must not end while the model is still getting better.
    """

    patience: int
    best_score: float = -1.0
    best_epoch: int = 0
    stale_epochs: int = 0
    lowest_loss: float = math.inf

    def update(self, epoch: int, score: float, val_loss: float) -> bool:
        """Record an epoch; True when its score is the best so far."""
        is_best = score > self.best_score
        progress = is_best or val_loss < self.lowest_loss
        self.stale_epochs = 0 if progress else self.stale_epochs + 1
        self.lowest_loss = min(self.lowest_loss, val_loss)
        if is_best:
            self.best_score, self.best_epoch = score, epoch
        return is_best

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs >= self.patience


def overfit_epoch(val_losses: Sequence[float], rise: float = OVERFIT_RISE) -> int | None:
    """The first epoch whose validation loss is more than `rise` above the lowest one before it.

    This is the "generalization loss" stopping rule (Prechelt, 1998). It only warns here: on the
    attribute task macro-F1 keeps improving after this point, so stopping would lose a better epoch.
    """
    lowest = math.inf
    for epoch, loss in enumerate(val_losses, start=1):
        if loss > lowest * (1 + rise):
            return epoch
        lowest = min(lowest, loss)
    return None
