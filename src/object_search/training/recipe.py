"""Training settings and the rules that need no deep-learning library.

Recipes are TOML files in `configs/train/`; every setting must be written out there.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_SEED = 42
WARMUP_START = 0.01


@dataclass(frozen=True)
class Recipe:
    model_name: str
    input_size: int
    batch_size: int
    max_epochs: int
    patience: int
    head_lr: float
    backbone_lr: float
    weight_decay: float
    label_smoothing: float
    clip_norm: float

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


def load_recipe(path: Path) -> Recipe:
    settings = tomllib.loads(path.read_text(encoding="utf-8"))
    expected = {field.name for field in fields(Recipe)}
    if set(settings) != expected:
        raise ValueError(
            f"{path}: missing settings {sorted(expected - set(settings))}, "
            f"unknown settings {sorted(set(settings) - expected)}"
        )
    return Recipe(**settings)


def run_name(model_name: str, task: str, dataset: str, version: str, seed: int) -> str:
    """The dataset version is part of the name, so a v2 run never replaces a v1 checkpoint."""
    suffix = "" if seed == DEFAULT_SEED else f"_seed{seed}"
    return f"M2_{model_name}_{task}_{dataset}_{version}{suffix}"


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Multiplier on the learning rate: linear warmup to 1, then cosine decay to 0."""
    if step < warmup_steps:
        return WARMUP_START + (1 - WARMUP_START) * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@dataclass
class EarlyStopping:
    """Remembers the best epoch and stops after `patience` epochs without a better one."""

    patience: int
    best_score: float = -1.0
    best_epoch: int = 0
    stale_epochs: int = 0

    def update(self, epoch: int, score: float) -> bool:
        """Record an epoch; True when it is the best so far."""
        if score > self.best_score:
            self.best_score, self.best_epoch, self.stale_epochs = score, epoch, 0
            return True
        self.stale_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs >= self.patience
