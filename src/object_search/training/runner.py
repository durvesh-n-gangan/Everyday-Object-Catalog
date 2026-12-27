"""Run one experiment: load the data, train, then write a checkpoint, history, graph and manifest.

The manifest ties a checkpoint to the exact data, code and library versions that made it.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from object_search.data.contracts import check_clean_table
from object_search.data.dataset import PhotoDataset, make_loader
from object_search.data.label_space import (
    LabelSpace,
    build_label_space,
    clean_table_path,
    load_table,
    select_dataset,
)
from object_search.data.manifest import compute_md5
from object_search.domain.records import SPLITS
from object_search.env import collect_environment
from object_search.evaluation.predict import CLASS_OUTPUT
from object_search.evaluation.report import write_metrics
from object_search.features.transforms import build_transform
from object_search.models.checkpoint import label_config, save_file, sha256_file
from object_search.models.factory import create_model
from object_search.training.curves import draw_curves
from object_search.training.loop import fit
from object_search.training.recipe import (
    DEFAULT_SEED,
    OVERFIT_RISE,
    Recipe,
    label_weights,
    logit_offsets,
    overfit_epoch,
    run_name,
)


@dataclass(frozen=True)
class Experiment:
    recipe: Recipe
    task: str
    dataset: str
    version: str
    seed: int = DEFAULT_SEED
    pretrained: bool = True

    @property
    def name(self) -> str:
        return run_name(
            self.recipe.model_name,
            self.task,
            self.dataset,
            self.version,
            self.seed,
            self.recipe.recipe,
        )


@dataclass(frozen=True)
class RunFiles:
    checkpoint: Path
    history: Path
    curves: Path  # the graph of the losses and macro-F1 per epoch
    manifest: Path
    state: Path  # full training state for resuming; removed when the run finishes


def run_files(output_dir: Path, name: str) -> RunFiles:
    return RunFiles(
        output_dir / f"{name}.pth",
        output_dir / f"{name}_history.json",
        output_dir / f"{name}_curves.png",
        output_dir / f"{name}_manifest.json",
        output_dir / f"{name}_state.pt",
    )


def plan_run(files: RunFiles, resume: bool, overwrite: bool) -> str:
    """What to do given the files already there: `start`, `resume` or `done`."""
    if overwrite:
        return "start"
    if files.manifest.exists():  # written last, so its run is complete
        if resume:
            return "done"
        raise FileExistsError(f"{files.checkpoint} is already trained; use --overwrite to redo it")
    if files.state.exists():
        if resume:
            return "resume"
        raise FileExistsError(f"{files.state} is unfinished; use --resume or --overwrite")
    return "start"


def run_experiment(
    root: Path,
    experiment: Experiment,
    output_dir: Path,
    device: str = "auto",
    resume: bool = False,
    overwrite: bool = False,
    log: Callable[[str], None] = print,
) -> RunFiles:
    files = run_files(output_dir, experiment.name)
    action = plan_run(files, resume, overwrite)
    if action == "done":
        log(f"{experiment.name}: already finished")
        return files
    import torch

    device = pick_device(device, torch.cuda.is_available())
    recipe, task = experiment.recipe, experiment.task
    table = select_dataset(load_table(root, experiment.version), experiment.dataset)
    check_clean_table(table, SPLITS)
    space = build_label_space(table)
    config = {
        **asdict(recipe),
        "run_name": experiment.name,
        "task": task,
        "dataset": experiment.dataset,
        "dataset_version": experiment.version,
        "data_md5": compute_md5(clean_table_path(root, experiment.version)),
        "seed": experiment.seed,
        "pretrained": experiment.pretrained,
        **label_config(space),
    }
    log(f"{experiment.name}: {action} on {device}")

    torch.manual_seed(experiment.seed)  # also seeds every CUDA device
    generator = torch.Generator().manual_seed(experiment.seed)
    pin_memory = device == "cuda"
    loaders = {}
    for split in ("train", "val"):  # the test split is never read here
        photos = PhotoDataset(
            table[table["split"] == split],
            root,
            task,
            space,
            build_transform(recipe.model_name, split == "train", recipe.input_size, recipe.augment),
        )
        shuffle = generator if split == "train" else None
        loaders[split] = make_loader(photos, recipe.batch_size, shuffle, pin_memory)
    counts = label_counts(loaders["train"].dataset.targets, task, space)
    weights = offsets = None
    if recipe.class_weight_power > 0:
        weights = {k: label_weights(n, recipe.class_weight_power) for k, n in counts.items()}
    if recipe.logit_adjustment > 0:
        offsets = {k: logit_offsets(n, recipe.logit_adjustment) for k, n in counts.items()}
    if action == "start":  # with --overwrite, a later --resume must not find the old run's files
        files.manifest.unlink(missing_ok=True)
        files.state.unlink(missing_ok=True)
    # A resumed run loads its own weights, so it needs no download.
    pretrained = experiment.pretrained and action == "start"
    result = fit(
        create_model(recipe.model_name, task, space, pretrained),
        loaders["train"],
        loaders["val"],
        recipe=recipe,
        task=task,
        space=space,
        device=device,
        state_path=files.state,
        config=config,
        weights=weights,
        offsets=offsets,
        resume=action == "resume",
        log=log,
    )

    save_file(
        files.checkpoint,
        {
            "state_dict": result.best_state,
            "config": config,
            "history": result.history,
            "best_epoch": result.best_epoch,
            "best_val_macro_f1": result.best_score,
        },
    )
    write_metrics(
        files.history, {"epochs": result.history}, experiment.version, source=experiment.name
    )
    draw_curves(result.history, experiment.name).savefig(files.curves, dpi=120)
    overfit = overfit_epoch([epoch["val_loss"] for epoch in result.history])
    manifest = {
        "run_name": experiment.name,
        "task": task,
        "dataset": experiment.dataset,
        "dataset_version": experiment.version,
        "data_md5": config["data_md5"],
        "checkpoint_sha256": sha256_file(files.checkpoint),
        "best_epoch": result.best_epoch,
        "best_val_macro_f1": result.best_score,
        "epochs_run": len(result.history),
        "overfit_epoch": overfit,
        "photos": {split: len(loader.dataset) for split, loader in loaders.items()},
        "seed": experiment.seed,
        "device": device,
        "recipe": asdict(recipe),
        "label_weights": weights,  # in the order of the label space; null = not used
        "logit_offsets": offsets,
        "code": git_state(root),
        "environment": collect_environment(),
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    files.manifest.write_text(text, encoding="utf-8")
    files.state.unlink()
    if overfit is not None:
        log(f"possible overfitting: validation loss up over {OVERFIT_RISE:.0%} in epoch {overfit}")
    log(
        f"{experiment.name}: best epoch {result.best_epoch}, macro-F1 {result.best_score:.4f}; "
        f"saved {files.checkpoint}"
    )
    return files


def label_counts(targets: Any, task: str, space: LabelSpace) -> dict[str, list[int]]:
    """Output (`class`, or an attribute group) -> number of photos of each label in `targets`."""
    names = {CLASS_OUTPUT: space.class_names} if task == "classification" else space.attributes
    columns = targets.reshape(-1, len(names)).T
    return {
        output: [int((column == i).sum()) for i in range(len(labels))]
        for (output, labels), column in zip(names.items(), columns, strict=True)
    }


def pick_device(requested: str, cuda_available: bool) -> str:
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise ValueError("no CUDA GPU is available; use --device cpu")
    return requested


def git_state(root: Path) -> dict[str, Any]:
    """The commit, and whether tracked files differ from it; empty outside a git checkout."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(root), *arguments]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}
