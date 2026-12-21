"""Tests for offline recommendation evaluation."""

import numpy as np
import pytest

from closet_canvas.rl_recommender.evaluation import (
    QueryEvaluation,
    calculate_coverage,
    calculate_hit_rate_at_k,
    calculate_intra_list_diversity,
    calculate_mrr_at_k,
    calculate_ndcg_at_k,
    calculate_pairwise_accuracy,
    calculate_precision_at_k,
    calculate_query_metrics,
    calculate_recall_at_k,
    calculate_regret,
    evaluate_rankings,
    rounds_to_threshold,
    validate_cutoffs,
)


def test_precision_at_k() -> None:
    ranked = ("A", "B", "C", "D")
    relevant = {"A", "C"}

    assert calculate_precision_at_k(ranked, relevant, 2) == 0.5
    assert calculate_precision_at_k(ranked, relevant, 4) == 0.5


def test_precision_at_k_uses_k_as_denominator() -> None:
    ranked = ("A",)
    relevant = {"A", "B"}

    assert calculate_precision_at_k(ranked, relevant, 5) == 0.2


def test_recall_at_k() -> None:
    ranked = ("A", "B", "C", "D")
    relevant = {"A", "C", "E"}

    assert calculate_recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)

    assert calculate_recall_at_k(ranked, relevant, 4) == pytest.approx(2 / 3)


def test_recall_at_k_with_no_relevant_products() -> None:
    assert calculate_recall_at_k(("A", "B"), set(), 2) == 0.0


def test_hit_rate_at_k() -> None:
    ranked = ("A", "B", "C")
    relevant = {"C"}

    assert calculate_hit_rate_at_k(ranked, relevant, 2) == 0.0
    assert calculate_hit_rate_at_k(ranked, relevant, 3) == 1.0


def test_ndcg_at_k_for_perfect_ranking() -> None:
    ranked = ("A", "B", "C")
    relevant = {"A", "B"}

    assert calculate_ndcg_at_k(ranked, relevant, 3) == pytest.approx(1.0)


def test_ndcg_at_k_penalizes_relevant_products_at_lower_positions() -> None:
    relevant = {"A", "B"}

    perfect = calculate_ndcg_at_k(
        ("A", "B", "C"),
        relevant,
        3,
    )

    reversed_ranking = calculate_ndcg_at_k(
        ("C", "B", "A"),
        relevant,
        3,
    )

    assert perfect == pytest.approx(1.0)
    assert reversed_ranking < perfect


def test_ndcg_at_k_with_no_relevant_products() -> None:
    assert calculate_ndcg_at_k(("A", "B"), set(), 2) == 0.0


def test_mrr_at_k() -> None:
    ranked = ("A", "B", "C")
    relevant = {"C"}

    assert calculate_mrr_at_k(ranked, relevant, 2) == 0.0
    assert calculate_mrr_at_k(ranked, relevant, 3) == pytest.approx(1 / 3)


def test_mrr_returns_first_relevant_position() -> None:
    ranked = ("A", "B", "C")
    relevant = {"A", "C"}

    assert calculate_mrr_at_k(ranked, relevant, 3) == 1.0


def test_validate_cutoffs_sorts_values() -> None:
    assert validate_cutoffs((10, 5, 20)) == (5, 10, 20)


@pytest.mark.parametrize(
    "cutoffs",
    [
        (),
        (0,),
        (-1,),
        (5, 5),
        (True,),
        (5.0,),
    ],
)
def test_validate_cutoffs_rejects_invalid_values(
    cutoffs: tuple,
) -> None:
    with pytest.raises(ValueError):
        validate_cutoffs(cutoffs)


def test_calculate_query_metrics() -> None:
    metrics = calculate_query_metrics(
        ranked_product_ids=("A", "B", "C"),
        relevant_product_ids={"A", "C"},
        cutoffs=(2,),
    )

    assert metrics["precision@2"] == 0.5
    assert metrics["recall@2"] == 0.5
    assert metrics["hit_rate@2"] == 1.0
    assert metrics["ndcg@2"] == pytest.approx(0.6131471927654584)
    assert metrics["mrr@2"] == 1.0


def test_evaluate_rankings_aggregates_query_metrics() -> None:
    rankings = {
        "user_1": ("A", "B", "C"),
        "user_2": ("D", "E", "F"),
    }

    relevance = {
        "user_1": {"A", "C"},
        "user_2": {"E"},
    }

    report = evaluate_rankings(
        rankings=rankings,
        relevance=relevance,
        cutoffs=(2,),
    )

    assert report.num_queries == 2
    assert report.num_recommendations == 6
    assert len(report.query_results) == 2

    assert report.metrics["precision@2"] == pytest.approx(0.5)
    assert report.metrics["recall@2"] == pytest.approx(0.75)
    assert report.metrics["hit_rate@2"] == pytest.approx(1.0)

    assert report.catalog_coverage is None
    assert report.intra_list_diversity is None


def test_evaluate_rankings_calculates_catalog_coverage() -> None:
    rankings = {
        "user_1": ("A", "B"),
        "user_2": ("B", "C"),
    }

    relevance = {
        "user_1": {"A"},
        "user_2": {"C"},
    }

    report = evaluate_rankings(
        rankings=rankings,
        relevance=relevance,
        cutoffs=(2,),
        catalog_product_ids={"A", "B", "C", "D"},
    )

    assert report.catalog_coverage == pytest.approx(0.75)


def test_evaluate_rankings_calculates_intra_list_diversity() -> None:
    rankings = {
        "user_1": ("A", "B"),
    }

    relevance = {
        "user_1": {"A"},
    }

    embeddings = {
        "A": np.array([1.0, 0.0]),
        "B": np.array([0.0, 1.0]),
    }

    report = evaluate_rankings(
        rankings=rankings,
        relevance=relevance,
        cutoffs=(2,),
        embeddings=embeddings,
    )

    assert report.intra_list_diversity == pytest.approx(1.0)


def test_identical_embeddings_have_zero_diversity() -> None:
    embeddings = {
        "A": np.array([1.0, 0.0]),
        "B": np.array([2.0, 0.0]),
    }

    diversity = calculate_intra_list_diversity(
        ("A", "B"),
        embeddings,
    )

    assert diversity == pytest.approx(0.0)


def test_single_product_list_has_zero_diversity() -> None:
    diversity = calculate_intra_list_diversity(
        ("A",),
        {"A": np.array([1.0, 0.0])},
    )

    assert diversity == 0.0


def test_empty_product_list_has_zero_diversity() -> None:
    assert calculate_intra_list_diversity((), {}) == 0.0


def test_evaluate_rankings_rejects_mismatched_query_ids() -> None:
    rankings = {
        "user_1": ("A", "B"),
    }

    relevance = {
        "user_2": {"A"},
    }

    with pytest.raises(ValueError, match="identical query IDs"):
        evaluate_rankings(rankings, relevance)


def test_evaluate_rankings_rejects_duplicate_products() -> None:
    rankings = {
        "user_1": ("A", "A"),
    }

    relevance = {
        "user_1": {"A"},
    }

    with pytest.raises(ValueError, match="duplicate"):
        evaluate_rankings(rankings, relevance)


def test_evaluate_rankings_rejects_unknown_catalog_products() -> None:
    rankings = {
        "user_1": ("A", "B"),
    }

    relevance = {
        "user_1": {"A"},
    }

    with pytest.raises(ValueError, match="outside the catalog"):
        evaluate_rankings(
            rankings,
            relevance,
            catalog_product_ids={"A", "C"},
        )


def test_diversity_rejects_missing_embeddings() -> None:
    with pytest.raises(ValueError, match="Missing embeddings"):
        calculate_intra_list_diversity(
            ("A", "B"),
            {"A": np.array([1.0, 0.0])},
        )


def test_diversity_rejects_zero_embeddings() -> None:
    with pytest.raises(ValueError, match="zero magnitude"):
        calculate_intra_list_diversity(
            ("A", "B"),
            {
                "A": np.array([0.0, 0.0]),
                "B": np.array([1.0, 0.0]),
            },
        )


def test_diversity_rejects_inconsistent_dimensions() -> None:
    with pytest.raises(ValueError, match="same dimension"):
        calculate_intra_list_diversity(
            ("A", "B"),
            {
                "A": np.array([1.0, 0.0]),
                "B": np.array([1.0, 0.0, 0.0]),
            },
        )


def test_report_metrics_are_immutable() -> None:
    report = evaluate_rankings(
        rankings={"user_1": ("A",)},
        relevance={"user_1": {"A"}},
        cutoffs=(1,),
    )

    with pytest.raises(TypeError):
        report.metrics["precision@1"] = 0.0


def test_query_evaluation_rejects_whitespace_query_id() -> None:
    with pytest.raises(ValueError, match="query_id"):
        QueryEvaluation(
            query_id="   ",
            metrics={"precision@1": 1.0},
            recommended_product_ids=("A",),
            relevant_product_count=1,
        )


def test_evaluate_rankings_rejects_whitespace_identifiers() -> None:
    with pytest.raises(ValueError, match="query ID"):
        evaluate_rankings(rankings={"   ": ("A",)}, relevance={"   ": {"A"}})

    with pytest.raises(ValueError, match="invalid product ID"):
        evaluate_rankings(rankings={"user_1": ("   ",)}, relevance={"user_1": {"A"}})

    with pytest.raises(ValueError, match="invalid product ID"):
        evaluate_rankings(rankings={"user_1": ("A",)}, relevance={"user_1": {"   "}})

    with pytest.raises(ValueError, match="catalog_product_ids"):
        evaluate_rankings(
            rankings={"user_1": ("A",)},
            relevance={"user_1": {"A"}},
            catalog_product_ids={"A", "   "},
        )


def test_diversity_rejects_whitespace_embedding_id() -> None:
    with pytest.raises(ValueError, match="nonempty strings"):
        calculate_intra_list_diversity(
            ("A", "B"),
            {"A": np.array([1.0, 0.0]), "   ": np.array([0.0, 1.0])},
        )


def test_regret_is_best_pool_utility_minus_best_shown_utility() -> None:
    assert calculate_regret(best_pool=1.0, best_shown=0.4) == pytest.approx(0.6)
    assert calculate_regret(best_pool=0.4, best_shown=0.4) == 0.0


def test_regret_rejects_shown_above_pool() -> None:
    with pytest.raises(ValueError, match="best_shown"):
        calculate_regret(best_pool=0.2, best_shown=0.5)


def test_pairwise_accuracy_counts_concordant_pairs() -> None:
    truth = [30.0, 10.0, 20.0]

    assert calculate_pairwise_accuracy([3.0, 1.0, 2.0], truth) == 1.0
    assert calculate_pairwise_accuracy([1.0, 3.0, 2.0], truth) == 0.0
    assert calculate_pairwise_accuracy([3.0, 2.0, 1.0], truth) == pytest.approx(2 / 3)


def test_pairwise_accuracy_ignores_tied_truth() -> None:
    assert calculate_pairwise_accuracy([1.0, 2.0, 3.0], [5.0, 5.0, 1.0]) == 0.0


def test_pairwise_accuracy_gives_tied_scores_half_credit() -> None:
    assert calculate_pairwise_accuracy([0.0, 0.0], [1.0, 2.0]) == 0.5


def test_pairwise_accuracy_rejects_too_few_items() -> None:
    with pytest.raises(ValueError, match="at least two"):
        calculate_pairwise_accuracy([1.0], [1.0])


def test_coverage_is_distinct_items_over_catalog_size() -> None:
    assert calculate_coverage([("a", "b"), ("b", "c")], catalog_size=4) == 0.75


def test_coverage_rejects_items_outside_catalog_size() -> None:
    with pytest.raises(ValueError, match="catalog_size"):
        calculate_coverage([("a", "b", "c")], catalog_size=2)


def test_rounds_to_threshold_returns_first_crossing() -> None:
    # 1-based: the third round reaches the threshold.
    assert rounds_to_threshold([0.1, 0.4, 0.6, 0.9], threshold=0.5) == 3


def test_rounds_to_threshold_returns_none_when_never_reached() -> None:
    assert rounds_to_threshold([0.1, 0.2], threshold=0.5) is None


class TestAnchorMetrics:
    """Known-value checks for retention, threshold and drift helpers (N2)."""

    CATALOG = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.6, 0.8]])

    def test_threshold_is_quantile_of_catalog_cosine(self) -> None:
        from closet_canvas.rl_recommender.evaluation import anchor_threshold

        # Cosines to [1, 0] are [1, 0, -1, 0.6]; sorted [-1, 0, 0.6, 1].
        # Median is between 0 and 0.6 at 0.3 (linear interpolation).
        assert anchor_threshold(
            self.CATALOG, [1.0, 0.0], quantile=0.5
        ) == pytest.approx(0.3)

    def test_threshold_rejects_bad_quantile(self) -> None:
        from closet_canvas.rl_recommender.evaluation import anchor_threshold

        with pytest.raises(ValueError, match="quantile"):
            anchor_threshold(self.CATALOG, [1.0, 0.0], quantile=1.0)

    def test_retention_is_share_at_or_above_threshold(self) -> None:
        from closet_canvas.rl_recommender.evaluation import anchor_retention

        shown = np.array([[1.0, 0.0], [0.0, 1.0]])
        assert anchor_retention(shown, [1.0, 0.0], threshold=0.5) == pytest.approx(0.5)
        assert anchor_retention(shown, [1.0, 0.0], threshold=-2.0) == pytest.approx(1.0)
        # Cosine 0 meets threshold 0.0 (inclusive comparison).
        assert anchor_retention(shown, [1.0, 0.0], threshold=0.0) == pytest.approx(1.0)

    def test_mean_cosine_to_reference(self) -> None:
        from closet_canvas.rl_recommender.evaluation import mean_cosine_to

        shown = np.array([[1.0, 0.0], [0.0, 1.0]])
        assert mean_cosine_to(shown, [1.0, 0.0]) == pytest.approx(0.5)

    def test_zero_vectors_are_rejected(self) -> None:
        from closet_canvas.rl_recommender.evaluation import mean_cosine_to

        with pytest.raises(ValueError, match="non-zero"):
            mean_cosine_to([[0.0, 0.0]], [1.0, 0.0])
