"""`objsearch env`: report the Python, library and CUDA versions of this environment.

Used to prove that a Colab runtime matches the lockfile. torch is imported only inside the
report, so the command works (and says so) when the deep-learning stack is not installed.
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

TRACKED_PACKAGES: tuple[str, ...] = (
    "object-search",
    "numpy",
    "pandas",
    "pillow",
    "scikit-learn",
    "scipy",
    "torch",
    "torchvision",
    "timm",
    "transformers",
    "torchmetrics",
)


def collect_environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _installed_version(name) for name in TRACKED_PACKAGES},
        "torch": _torch_details(),
    }


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, help="also write the JSON report to this file")


def run(args: argparse.Namespace) -> int:
    report = json.dumps(collect_environment(), indent=2, sort_keys=True)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    return 0


def _installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _torch_details() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {
            "installed": False,
            "version": None,
            "cuda_version": None,
            "cuda_available": False,
            "device": None,
        }
    cuda_available = bool(torch.cuda.is_available())
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "device": torch.cuda.get_device_name(0) if cuda_available else None,
    }
