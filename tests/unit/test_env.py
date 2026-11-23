"""Tests for the environment report written by `objsearch env`."""

from __future__ import annotations

import json
import platform
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from object_search.cli import main
from object_search.env import TRACKED_PACKAGES, collect_environment


def test_reports_python_and_every_tracked_package() -> None:
    info = collect_environment()

    assert info["python"] == platform.python_version()
    assert set(info["packages"]) == set(TRACKED_PACKAGES)
    assert info["packages"]["numpy"]  # a base dependency is always installed


def test_reports_torch_as_absent_when_it_cannot_be_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError

    torch_info = collect_environment()["torch"]

    assert torch_info == {
        "installed": False,
        "version": None,
        "cuda_version": None,
        "cuda_available": False,
        "device": None,
    }


def test_reports_cuda_details_from_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "9.9.0"  # type: ignore[attr-defined]
    fake_torch.version = SimpleNamespace(cuda="12.4")  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True, get_device_name=lambda index: f"Tesla T4 #{index}"
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    torch_info = collect_environment()["torch"]

    assert torch_info == {
        "installed": True,
        "version": "9.9.0",
        "cuda_version": "12.4",
        "cuda_available": True,
        "device": "Tesla T4 #0",
    }


def test_env_command_prints_and_writes_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "manifests" / "env.json"

    assert main(["env", "--output", str(output)]) == 0

    written = json.loads(output.read_text())
    printed = json.loads(capsys.readouterr().out)
    assert written == printed
    assert written["python"] == platform.python_version()
