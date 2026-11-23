"""Every module must import cleanly without pulling in the deep-learning stack."""

from __future__ import annotations

import subprocess
import sys

IMPORT_ALL = """
import importlib, pkgutil, sys
import object_search
names = [
    m.name
    for m in pkgutil.walk_packages(object_search.__path__, "object_search.")
    if not m.name.endswith("__main__")
]
for name in names:
    importlib.import_module(name)
heavy = sorted(k for k in ("torch", "torchvision", "timm", "transformers") if k in sys.modules)
print(len(names))
print(",".join(heavy))
"""


def test_every_module_imports_without_deep_learning_libraries() -> None:
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_ALL], capture_output=True, text=True, check=True
    )

    count, heavy = result.stdout.splitlines()
    assert int(count) >= 12
    assert heavy == ""
