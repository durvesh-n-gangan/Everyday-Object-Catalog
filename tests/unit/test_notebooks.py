"""The notebooks only start commands, so check that what they start exists."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from object_search.cli import COMMANDS

NOTEBOOKS = ("final_project", "demo", "train_kaggle", "train_colab")


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_a_notebook_uses_real_commands_and_files(repo_root: Path, name: str) -> None:
    notebook = json.loads((repo_root / "notebooks" / f"{name}.ipynb").read_text())
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    code = "\n".join("".join(cell["source"]) for cell in cells)

    assert not any(cell["outputs"] for cell in cells)
    if name != "train_colab":  # it has %cd and !pip lines
        compile(code, name, "exec")
    started = re.findall(r"objsearch\(\s*'([a-z-]+)'|'object_search', '([a-z-]+)'", code)
    commands = {first or second for first, second in started}
    assert commands <= set(COMMANDS)
    assert commands or name in ("demo", "train_colab")
    for path in re.findall(r"'(configs/[\w/]+\.toml|tests/[\w/]+)'", code):
        assert (repo_root / path).exists(), path
