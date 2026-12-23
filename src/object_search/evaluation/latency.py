"""Measure how long one call takes (e.g. one model forward pass on CPU)."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

DEFAULT_WARMUP = 5
DEFAULT_REPEATS = 30


def measure_latency(
    call: Callable[[], object],
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, float | int]:
    if repeats < 2:
        raise ValueError("need at least two timed repeats")
    for _ in range(warmup):
        call()
    timings_ms = []
    for _ in range(repeats):
        start = clock()
        call()
        timings_ms.append((clock() - start) * 1000.0)
    return {
        "repeats": repeats,
        "mean_ms": statistics.fmean(timings_ms),
        "std_ms": statistics.stdev(timings_ms),
    }
