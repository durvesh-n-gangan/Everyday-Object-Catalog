"""Confidence calibration: temperature scaling and expected calibration error (ECE).

The notebook fitted the temperature with torch's LBFGS; this version uses scipy so it runs
without torch. Both minimize the same negative log-likelihood over log(T).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

LOG_T_BOUNDS = (-3.0, 3.0)  # T between ~0.05 and ~20
ECE_BINS = 15


def negative_log_likelihood(logits: np.ndarray, targets: np.ndarray, temperature: float) -> float:
    log_probs = log_softmax(np.asarray(logits, dtype=float) / temperature, axis=1)
    return float(-log_probs[np.arange(len(targets)), targets].mean())


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """The single T that makes softmax(logits / T) best match the targets."""
    targets = np.asarray(targets, dtype=int)
    result = minimize_scalar(
        lambda log_t: negative_log_likelihood(logits, targets, float(np.exp(log_t))),
        bounds=LOG_T_BOUNDS,
        method="bounded",
    )
    return float(np.exp(result.x))


def expected_calibration_error(
    probabilities: np.ndarray, targets: np.ndarray, n_bins: int = ECE_BINS
) -> float:
    """Gap between confidence and accuracy, averaged over equal-width confidence bins."""
    probabilities, targets = _checked(probabilities, targets)
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == targets).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(total)


def calibrate(logits: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    logits, targets = _checked(logits, targets)
    temperature = fit_temperature(logits, targets)
    return {
        "temperature": temperature,
        "ece_before": expected_calibration_error(softmax(logits, axis=1), targets),
        "ece_after": expected_calibration_error(softmax(logits / temperature, axis=1), targets),
    }


def _checked(scores: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coerce to a float matrix and integer class indices, one target per row."""
    scores = np.asarray(scores, dtype=float)
    targets = np.asarray(targets, dtype=int)
    if scores.ndim != 2 or scores.shape[0] != len(targets):
        raise ValueError(f"{scores.shape[0]} rows of logits but {len(targets)} targets")
    return scores, targets
