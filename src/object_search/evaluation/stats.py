"""Statistics for comparing models: McNemar's test and seed summaries."""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from scipy.stats import binomtest


def mcnemar(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, float | int]:
    """Exact McNemar test on paired per-photo correctness of two models.

    b = photos only model A got right, c = photos only model B got right.
    """
    if len(correct_a) != len(correct_b):
        raise ValueError(f"{len(correct_a)} results for A but {len(correct_b)} for B")
    b = sum(1 for a, other in zip(correct_a, correct_b, strict=True) if a and not other)
    c = sum(1 for a, other in zip(correct_a, correct_b, strict=True) if other and not a)
    p_value = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"only_a_right": b, "only_b_right": c, "p_value": float(p_value)}


def seed_summary(values: Sequence[float]) -> dict[str, float | int]:
    """Mean and sample standard deviation across training seeds."""
    if len(values) < 2:
        raise ValueError("need at least two seeds for a standard deviation")
    return {
        "seeds": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values),
    }
