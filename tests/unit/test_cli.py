"""Tests for the `objsearch` command-line entry point."""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import entry_points

import pytest

from object_search import cli
from object_search.cli import main

ALL_COMMANDS = [
    "data",
    "env",
    "clean",
    "review",
    "evaluate",
    "train",
    "compare-recipes",
    "analyze",
    "build-index",
    "benchmark",
    "search",
    "predict",
    "demo",
    "serve",
]


def test_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in ALL_COMMANDS:
        assert command in out


def test_no_command_prints_usage_and_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_unknown_command_is_rejected() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["not-a-command"])

    assert exc.value.code == 2


def test_a_planned_command_names_its_step(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    later = cli.Command("object_search.not_there", "S99", "A later step")
    monkeypatch.setattr(cli, "COMMANDS", {"later": later})

    assert main(["later"]) == 2

    err = capsys.readouterr().err
    assert "S99" in err
    assert "not built yet" in err


def test_subcommand_help_is_available(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["data", "--help"])

    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "verify" in out
    assert "manifest" in out


def test_python_dash_m_runs_the_cli() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "object_search", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "objsearch" in result.stdout


def test_console_script_is_registered() -> None:
    scripts = entry_points(group="console_scripts", name="objsearch")

    assert [script.value for script in scripts] == ["object_search.cli:main"]
