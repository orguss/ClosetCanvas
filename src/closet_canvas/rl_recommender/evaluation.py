"""Offline evaluation metrics for recommendation rankings."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import log2
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike, NDArray

from closet_canvas.rl_recommender.types import validate_id


@dataclass(frozen=True, slots=True)
class QueryEvaluation:
    """Evaluation metrics for one recommendation query."""

    query_id: str
    metrics: Mapping[str, float]
    recommended_product_ids: tuple[str, ...]
    relevant_product_count: int

    def __post_init__(self) -> None:
        validate_id(self.query_id, "query_id")

        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(dict(self.metrics)),
        )

        object.__setattr__(
            self,
            "recommended_product_ids",
            tuple(self.recommended_product_ids),
        )


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Aggregated offline evaluation results."""

    metrics: Mapping[str, float | None]
    query_results: tuple[QueryEvaluation, ...]
    num_queries: int
    num_recommendations: int
    catalog_coverage: float | None
    intra_list_diversity: float | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(dict(self.metrics)),
        )

        object.__setattr__(
            self,
            "query_results",
            tuple(self.query_results),
        )


def validate_cutoffs(cutoffs: Sequence[int]) -> tuple[int, ...]:
    """Validate and normalize evaluation cutoffs."""

    normalized = tuple(cutoffs)

    if not normalized:
        raise ValueError("At least one evaluation cutoff is required.")

    if any(
        isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff <= 0
        for cutoff in normalized
    ):
        raise ValueError("Every cutoff must be a positive integer.")

    if len(set(normalized)) != len(normalized):
        raise ValueError("Evaluation cutoffs must be unique.")

    return tuple(sorted(normalized))


def validate_rankings(
    rankings: Mapping[str, Sequence[str]],
    relevance: Mapping[str, Collection[str]],
) -> None:
    """Validate recommendation rankings and relevance annotations."""

    if not rankings:
        raise ValueError("rankings must contain at least one query.")

    if set(rankings) != set(relevance):
        raise ValueError("rankings and relevance must contain identical query IDs.")

    for query_id, product_ids in rankings.items():
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError("Every query ID must be a nonempty string.")

        if isinstance(product_ids, (str, bytes)):
            raise TypeError(
                f"Ranking for query {query_id!r} must be a sequence "
                "of product IDs, not a string."
            )

        if not isinstance(product_ids, Sequence):
            raise TypeError(f"Ranking for query {query_id!r} must be a sequence.")

        if any(
            not isinstance(product_id, str) or not product_id.strip()
            for product_id in product_ids
        ):
            raise ValueError(
                f"Ranking for query {query_id!r} contains an invalid product ID."
            )

        if len(product_ids) != len(set(product_ids)):
            raise ValueError(
                f"Ranking for query {query_id!r} contains duplicate product IDs."
            )

        relevant_ids = relevance[query_id]

        if isinstance(relevant_ids, (str, bytes)):
            raise TypeError(
                f"Relevance for query {query_id!r} must be a collection "
                "of product IDs, not a string."
            )

        if not isinstance(relevant_ids, Collection):
            raise TypeError(f"Relevance for query {query_id!r} must be a collection.")

        if any(
            not isinstance(product_id, str) or not product_id.strip()
            for product_id in relevant_ids
        ):
            raise ValueError(
                f"Relevance for query {query_id!r} contains an invalid product ID."
            )


def calculate_precision_at_k(
    ranked_product_ids: Sequence[str],
    relevant_product_ids: Collection[str],
    k: int,
) -> float:
    """Calculate Precision@K using binary relevance."""

    validate_single_cutoff(k)

    recommended = ranked_product_ids[:k]

    if not recommended:
        return 0.0

    relevant_count = sum(
        product_id in relevant_product_ids for product_id in recommended
    )

    return relevant_count / k


def calculate_recall_at_k(
    ranked_product_ids: Sequence[str],
    relevant_product_ids: Collection[str],
    k: int,
) -> float:
    """Calculate Recall@K using binary relevance."""

    validate_single_cutoff(k)

    if not relevant_product_ids:
        return 0.0

    recommended = ranked_product_ids[:k]

    relevant_count = sum(
        product_id in relevant_product_ids for product_id in recommended
    )

    return relevant_count / len(relevant_product_ids)


def calculate_hit_rate_at_k(
    ranked_product_ids: Sequence[str],
    relevant_product_ids: Collection[str],
    k: int,
) -> float:
    """Return one if at least one relevant product appears in the top K."""

    validate_single_cutoff(k)

    return float(
        any(product_id in relevant_product_ids for product_id in ranked_product_ids[:k])
    )


def calculate_ndcg_at_k(
    ranked_product_ids: Sequence[str],
    relevant_product_ids: Collection[str],
    k: int,
) -> float:
    """Calculate binary-relevance Normalized Discounted Cumulative Gain."""

    validate_single_cutoff(k)

    if not relevant_product_ids:
        return 0.0

    recommended = ranked_product_ids[:k]

    dcg = sum(
        1.0 / log2(position + 1)
        for position, product_id in enumerate(recommended, start=1)
        if product_id in relevant_product_ids
    )

    ideal_relevant_count = min(len(relevant_product_ids), k)

    ideal_dcg = sum(
        1.0 / log2(position + 1) for position in range(1, ideal_relevant_count + 1)
    )

    if ideal_dcg == 0.0:
        return 0.0

    return dcg / ideal_dcg


def calculate_mrr_at_k(
    ranked_product_ids: Sequence[str],
    relevant_product_ids: Collection[str],
    k: int,
) -> float:
    """Calculate reciprocal rank of the first relevant product in top K."""

    validate_single_cutoff(k)

    for position, product_id in enumerate(
        ranked_product_ids[:k],
        start=1,
    ):
        if product_id in relevant_product_ids:
            return 1.0 / position

    return 0.0


def validate_single_cutoff(k: int) -> None:
    """Validate an individual metric cutoff."""

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")


def calculate_query_metrics(
    ranked_product_ids: Sequence[str],
    relevant_product_ids: Collection[str],
    cutoffs: Sequence[int],
) -> dict[str, float]:
    """Calculate all ranking metrics for one query."""

    metrics: dict[str, float] = {}

    for k in cutoffs:
        metrics[f"precision@{k}"] = calculate_precision_at_k(
            ranked_product_ids,
            relevant_product_ids,
            k,
        )

        metrics[f"recall@{k}"] = calculate_recall_at_k(
            ranked_product_ids,
            relevant_product_ids,
            k,
        )

        metrics[f"hit_rate@{k}"] = calculate_hit_rate_at_k(
            ranked_product_ids,
            relevant_product_ids,
            k,
        )

        metrics[f"ndcg@{k}"] = calculate_ndcg_at_k(
            ranked_product_ids,
            relevant_product_ids,
            k,
        )

        metrics[f"mrr@{k}"] = calculate_mrr_at_k(
            ranked_product_ids,
            relevant_product_ids,
            k,
        )

    return metrics


def validate_embeddings(
    embeddings: Mapping[str, ArrayLike],
) -> dict[str, NDArray[np.float64]]:
    """Validate product embeddings and convert them to float64 vectors."""

    if not embeddings:
        raise ValueError("embeddings must not be empty.")

    validated: dict[str, NDArray[np.float64]] = {}
    expected_dimension: int | None = None

    for product_id, embedding in embeddings.items():
        if not isinstance(product_id, str) or not product_id.strip():
            raise ValueError("Embedding product IDs must be nonempty strings.")

        vector = np.asarray(embedding, dtype=np.float64)

        if vector.ndim != 1 or vector.size == 0:
            raise ValueError(
                f"Embedding for {product_id!r} must be a nonempty "
                "one-dimensional vector."
            )

        if not np.all(np.isfinite(vector)):
            raise ValueError(
                f"Embedding for {product_id!r} contains non-finite values."
            )

        if expected_dimension is None:
            expected_dimension = vector.size
        elif vector.size != expected_dimension:
            raise ValueError("All embeddings must have the same dimension.")

        if np.linalg.norm(vector) == 0.0:
            raise ValueError(f"Embedding for {product_id!r} has zero magnitude.")

        validated[product_id] = vector

    return validated


def _mean_pairwise_cosine_distance(
    product_ids: Sequence[str],
    validated_embeddings: Mapping[str, NDArray[np.float64]],
) -> float:
    if len(product_ids) < 2:
        return 0.0

    missing_ids = set(product_ids).difference(validated_embeddings)

    if missing_ids:
        raise ValueError(
            f"Missing embeddings for recommended products: {sorted(missing_ids)}"
        )

    vectors = np.stack([validated_embeddings[product_id] for product_id in product_ids])

    norms = np.linalg.norm(vectors, axis=1)
    normalized_vectors = vectors / norms[:, np.newaxis]

    similarity_matrix = normalized_vectors @ normalized_vectors.T

    upper_triangle = similarity_matrix[np.triu_indices(len(product_ids), k=1)]

    distances = 1.0 - np.clip(upper_triangle, -1.0, 1.0)

    return float(np.mean(distances))


def calculate_intra_list_diversity(
    product_ids: Sequence[str],
    embeddings: Mapping[str, ArrayLike],
) -> float:
    """Calculate mean pairwise cosine distance within a recommendation list.

    Cosine distance is defined as 1 - cosine similarity.
    The result ranges from 0 to 2.
    """

    if len(product_ids) < 2:
        return 0.0

    validated_embeddings = validate_embeddings(embeddings)

    return _mean_pairwise_cosine_distance(product_ids, validated_embeddings)


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]],
    relevance: Mapping[str, Collection[str]],
    cutoffs: Sequence[int] = (5, 10),
    catalog_product_ids: Collection[str] | None = None,
    embeddings: Mapping[str, ArrayLike] | None = None,
) -> EvaluationReport:
    """Evaluate recommendation rankings against ground-truth relevance.

    Notes:
        Queries with no relevant products receive zero recall, NDCG,
        hit rate, and MRR. They remain included in macro averages.
        Precision uses K as its denominator, even when fewer than K
        products were returned.
    """

    validate_rankings(rankings, relevance)
    normalized_cutoffs = validate_cutoffs(cutoffs)

    if catalog_product_ids is not None:
        if isinstance(catalog_product_ids, (str, bytes)):
            raise TypeError("catalog_product_ids must be a collection.")

        if not isinstance(catalog_product_ids, Collection):
            raise TypeError("catalog_product_ids must be a collection.")

        if any(
            not isinstance(product_id, str) or not product_id.strip()
            for product_id in catalog_product_ids
        ):
            raise ValueError("catalog_product_ids contains an invalid product ID.")

        if not catalog_product_ids:
            raise ValueError("catalog_product_ids must not be empty.")

    if embeddings is not None:
        validated_embeddings = validate_embeddings(embeddings)
    else:
        validated_embeddings = None

    query_results: list[QueryEvaluation] = []

    for query_id, ranked_product_ids in rankings.items():
        query_metrics = calculate_query_metrics(
            ranked_product_ids,
            relevance[query_id],
            normalized_cutoffs,
        )

        query_results.append(
            QueryEvaluation(
                query_id=query_id,
                metrics=query_metrics,
                recommended_product_ids=tuple(ranked_product_ids),
                relevant_product_count=len(relevance[query_id]),
            )
        )

    metric_names = tuple(query_results[0].metrics)

    aggregate_metrics = {
        metric_name: float(
            np.mean([result.metrics[metric_name] for result in query_results])
        )
        for metric_name in metric_names
    }

    recommended_product_ids = {
        product_id
        for result in query_results
        for product_id in result.recommended_product_ids
    }

    if catalog_product_ids is not None:
        catalog_ids = set(catalog_product_ids)

        unknown_ids = recommended_product_ids.difference(catalog_ids)

        if unknown_ids:
            raise ValueError(
                "Recommendations contain products outside the catalog: "
                f"{sorted(unknown_ids)}"
            )

        catalog_coverage = len(recommended_product_ids) / len(catalog_ids)
    else:
        catalog_coverage = None

    if validated_embeddings is not None:
        query_diversities = [
            _mean_pairwise_cosine_distance(
                result.recommended_product_ids,
                validated_embeddings,
            )
            for result in query_results
        ]

        intra_list_diversity = float(np.mean(query_diversities))
    else:
        intra_list_diversity = None

    return EvaluationReport(
        metrics=aggregate_metrics,
        query_results=tuple(query_results),
        num_queries=len(query_results),
        num_recommendations=sum(
            len(result.recommended_product_ids) for result in query_results
        ),
        catalog_coverage=catalog_coverage,
        intra_list_diversity=intra_list_diversity,
    )


def calculate_regret(best_pool: float, best_shown: float) -> float:
    """Return the utility gap between the best pool item and the best shown item.

    Simulation-only: it needs ground-truth utilities. Zero means the slate
    offered the best item the pool contained.
    """
    if not np.isfinite(best_pool) or not np.isfinite(best_shown):
        raise ValueError("regret inputs must be finite.")

    if best_shown > best_pool:
        raise ValueError("best_shown cannot exceed best_pool.")

    return float(best_pool - best_shown)


def calculate_pairwise_accuracy(
    scores: ArrayLike,
    truth: ArrayLike,
) -> float:
    """Return the share of truth-ordered pairs that ``scores`` orders the same way.

    Pairs tied in ``truth`` are excluded. Pairs tied in ``scores`` count half, so
    an uninformed scorer (for example a zero preference) scores 0.5 in
    expectation. Simulation-only: it needs ground truth.
    """
    predicted = np.asarray(scores, dtype=np.float64)
    actual = np.asarray(truth, dtype=np.float64)

    if predicted.ndim != 1 or predicted.shape != actual.shape:
        raise ValueError("scores and truth must be 1-D arrays of equal length.")

    if predicted.size < 2:
        raise ValueError("pairwise accuracy needs at least two items.")

    if not (np.isfinite(predicted).all() and np.isfinite(actual).all()):
        raise ValueError("scores and truth must be finite.")

    first, second = np.triu_indices(predicted.size, k=1)
    truth_gap = actual[first] - actual[second]
    comparable = truth_gap != 0.0

    if not comparable.any():
        raise ValueError("truth has no untied pairs.")

    predicted_gap = predicted[first] - predicted[second]
    predicted_sign = np.sign(predicted_gap[comparable])
    credit = np.where(
        predicted_sign == 0.0,
        0.5,
        (predicted_sign == np.sign(truth_gap[comparable])).astype(np.float64),
    )

    return float(credit.mean())


def calculate_coverage(
    pools: Iterable[Collection[str]],
    catalog_size: int,
) -> float:
    """Return the share of the catalog that appears in at least one pool."""
    if isinstance(catalog_size, bool) or not isinstance(catalog_size, int):
        raise TypeError("catalog_size must be an integer.")

    if catalog_size <= 0:
        raise ValueError("catalog_size must be positive.")

    seen: set[str] = set()

    for pool in pools:
        seen.update(pool)

    if len(seen) > catalog_size:
        raise ValueError("pools contain more distinct items than catalog_size.")

    return len(seen) / catalog_size


def rounds_to_threshold(
    values: Sequence[float],
    threshold: float,
) -> int | None:
    """Return the first 1-based round whose value reaches ``threshold``, else None."""
    for round_index, value in enumerate(values, start=1):
        if value >= threshold:
            return round_index

    return None


def _unit_rows(vectors: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("embeddings must be non-zero to measure cosine similarity")
    return values / norms


def anchor_threshold(
    catalog_embeddings: ArrayLike,
    anchor: ArrayLike,
    quantile: float = 0.1,
) -> float:
    """Return the catalog cosine level that counts as "still near the anchor".

    The threshold is the ``quantile`` of catalog cosine similarities to the anchor,
    so a random catalog item clears it with probability about ``1 - quantile``.
    Simulation-only in use: the anchor is the user's stated preference.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be strictly between 0 and 1")
    similarities = _unit_rows(catalog_embeddings) @ _unit_rows(anchor)
    return float(np.quantile(similarities, quantile))


def anchor_retention(
    shown_embeddings: ArrayLike,
    anchor: ArrayLike,
    threshold: float,
) -> float:
    """Return the share of shown items whose cosine to the anchor reaches ``threshold``."""
    similarities = _unit_rows(shown_embeddings) @ _unit_rows(anchor)
    if similarities.size == 0:
        raise ValueError("at least one shown embedding is required")
    return float(np.mean(similarities >= threshold))


def mean_cosine_to(vectors: ArrayLike, reference: ArrayLike) -> float:
    """Return the mean cosine similarity of each vector to one reference vector."""
    similarities = _unit_rows(vectors) @ _unit_rows(reference)
    if similarities.size == 0:
        raise ValueError("at least one vector is required")
    return float(np.mean(similarities))
