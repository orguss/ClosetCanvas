"""Catalog strata for a stratified candidate pool (plan C13).

Cosine k-means on the normalized catalog embeddings. Deterministic for a given seed:
centroids start from a seeded permutation of the catalog and Lloyd iterations are
fixed-count. Used only when ``SlateConfig.pool_strata > 1``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

LLOYD_ITERATIONS = 25


def assign_strata(
    embeddings: ArrayLike,
    clusters: int,
    seed: int,
) -> NDArray[np.int64]:
    """Return one stratum label per embedding row, in ``range(clusters)``."""
    if isinstance(clusters, bool) or not isinstance(clusters, int) or clusters < 1:
        raise ValueError("clusters must be a positive integer")

    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < clusters:
        raise ValueError("need at least one embedding per cluster")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("embeddings must be non-zero")
    unit = matrix / norms

    if clusters == 1:
        return np.zeros(matrix.shape[0], dtype=np.int64)

    start = np.random.default_rng(seed).permutation(matrix.shape[0])[:clusters]
    centroids = unit[start].copy()

    labels = np.zeros(matrix.shape[0], dtype=np.int64)
    for _ in range(LLOYD_ITERATIONS):
        labels = np.argmax(unit @ centroids.T, axis=1).astype(np.int64)
        for cluster in range(clusters):
            members = unit[labels == cluster]
            if members.size:
                mean = members.mean(axis=0)
                centroids[cluster] = mean / np.linalg.norm(mean)
    return labels
