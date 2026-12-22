"""Paired bootstrap intervals and Holm adjustment for benchmark comparisons.

Each comparison is a vector of paired differences (one per simulated user and
seed). Resampling the pairs keeps the pairing that common random numbers create.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def _validated_differences(differences: Sequence[float] | NDArray) -> NDArray:
    values = np.asarray(differences, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("differences must be a non-empty 1-D sequence.")

    # One unit gives a zero-width interval and a p-value at its resampling floor.
    if values.size < 2:
        raise ValueError("differences need at least 2 paired units.")

    if not np.isfinite(values).all():
        raise ValueError("differences must be finite.")

    return values


def _bootstrap_means(
    values: NDArray,
    rng: np.random.Generator,
    n_resamples: int,
) -> NDArray:
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")

    indices = rng.integers(0, values.size, size=(n_resamples, values.size))
    return values[indices].mean(axis=1)


def paired_bootstrap_ci(
    differences: Sequence[float] | NDArray,
    *,
    rng: np.random.Generator,
    n_resamples: int = 10_000,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Return ``(mean, low, high)`` of a percentile bootstrap interval."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1.")

    values = _validated_differences(differences)
    means = _bootstrap_means(values, rng, n_resamples)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])

    return float(values.mean()), float(low), float(high)


def paired_bootstrap_pvalue(
    differences: Sequence[float] | NDArray,
    *,
    rng: np.random.Generator,
    n_resamples: int = 10_000,
) -> float:
    """Return a two-sided bootstrap p-value for a zero mean difference.

    Uses the bootstrap distribution of the mean, shifted to be centered at zero.
    The p-value is floored at ``1 / (n_resamples + 1)``.
    """
    values = _validated_differences(differences)
    means = _bootstrap_means(values, rng, n_resamples)
    centered = means - values.mean()
    observed = abs(values.mean())
    extreme = np.count_nonzero(np.abs(centered) >= observed)

    return float(min(1.0, (extreme + 1) / (n_resamples + 1)))


def holm_adjust(p_values: Sequence[float] | NDArray) -> NDArray:
    """Return Holm step-down adjusted p-values in the input order."""
    values = np.asarray(p_values, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("p-values must be a non-empty 1-D sequence.")

    if not (np.isfinite(values).all() and ((values >= 0.0) & (values <= 1.0)).all()):
        raise ValueError("p-values must be finite and between 0 and 1.")

    order = np.argsort(values, kind="stable")
    count = values.size
    scaled = values[order] * (count - np.arange(count))
    monotone = np.maximum.accumulate(scaled)
    adjusted = np.empty(count, dtype=np.float64)
    adjusted[order] = np.minimum(monotone, 1.0)

    return adjusted
