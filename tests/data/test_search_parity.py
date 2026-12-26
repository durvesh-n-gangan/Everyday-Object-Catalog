"""Search must reproduce the notebook's results from its saved models (blueprint S11).

The expected numbers and the 50 queries come from retrieval_benchmark.json, which the notebook
computed in half precision on a GPU, so this needs a GPU too, either CUDA or Apple's.
"""

# ruff: noqa: E402  (the skips below must run before the torch-only imports)
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from object_search.retrieval.benchmark import BenchmarkQuery, build_queries, run_benchmark
from object_search.retrieval.index import build_index

RESULTS = Path("results_colab") / "DL_project_patched"
MODEL = "mobilevit_s"

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(
        not (torch.cuda.is_available() or torch.backends.mps.is_available()),
        reason="the saved results were computed in half precision, which needs a GPU",
    ),
]


def test_search_gives_the_notebooks_precision_and_recall(repo_root: Path) -> None:
    saved = json.loads((repo_root / RESULTS / "retrieval_benchmark.json").read_text())
    expected = saved["results"][f"fine-tuned {MODEL}"]
    old_queries = [
        BenchmarkQuery(q["text"], q["class"], q["color"], q["material"]) for q in saved["queries"]
    ]
    index = build_index(
        repo_root,
        *(
            repo_root / RESULTS / f"M2_patched_{MODEL}_{task}_D2.pth"
            for task in ("classification", "attributes")
        ),
        version="v1",
        split="val",
        device="cuda" if torch.cuda.is_available() else "mps",
    )
    labels, attributes = list(index.photos["class_label"]), list(index.photos["attributes"])

    # Reading the query's words finds the same class, color and material as the labels do.
    found = run_benchmark(
        old_queries,
        labels,
        attributes,
        {"text": lambda q: index.field_scores(index.vocabulary.parse(q.text))},
    )["text"]

    assert found["precision_at_5"] == pytest.approx(expected["precision@5"], abs=0.005)
    assert found["recall_at_10"] == pytest.approx(expected["recall@10"], abs=0.005)
    # Equally common combinations were in no fixed order, so a few of the 50 queries differ.
    assert len(set(old_queries) & set(build_queries(labels, attributes))) >= 45
