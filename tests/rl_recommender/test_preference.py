"""Tests for user preference estimation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest
from numpy.typing import NDArray

from closet_canvas.recommendation.domain.config import PreferenceConfig
from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.preference import PreferenceEstimator
from closet_canvas.recommendation.domain.types import (
    RankingFeedback,
    UserPreferenceState,
)


class MockCatalog:
    """In-memory catalog for preference estimation tests."""

    def __init__(
        self,
        embeddings: Mapping[str, NDArray[np.float32]],
    ) -> None:
        self.embeddings = embeddings

    def get_embedding(self, product_id: str) -> NDArray[np.float32]:
        """Return an embedding by product ID."""
        try:
            return self.embeddings[product_id]
        except KeyError as error:
            raise KeyError(f"unknown product ID: {product_id}") from error


@pytest.fixture
def catalog() -> MockCatalog:
    """Provide deterministic product embeddings."""
    return MockCatalog(
        {
            "A": np.array([1.0, 0.0], dtype=np.float32),
            "B": np.array([0.0, 1.0], dtype=np.float32),
            "C": np.array([-1.0, 0.0], dtype=np.float32),
        }
    )


@pytest.fixture
def estimator() -> PreferenceEstimator:
    """Provide deterministic preference estimator settings."""
    return PreferenceEstimator(
        PreferenceConfig(
            learning_rate=0.1,
            optimization_steps=100,
            regularization=0.01,
            initialization="zero",
        )
    )


@pytest.fixture
def state() -> UserPreferenceState:
    """Provide an uninitialized preference state."""
    return UserPreferenceState(user_id="user-1")


def make_feedback(
    ranked_product_ids: tuple[str, ...],
    user_id: str = "user-1",
) -> ProcessedFeedback:
    """Create processed ranking feedback for a test user.

    Mirrors FeedbackProcessor's derived signals. Built directly because a
    single-item ranking has no pairs or rewards and cannot pass the processor.
    """
    feedback = RankingFeedback(
        recommendation_id="recommendation-1",
        user_id=user_id,
        ranked_product_ids=ranked_product_ids,
    )
    last_index = max(len(ranked_product_ids) - 1, 1)

    return ProcessedFeedback(
        feedback=feedback,
        displayed_positions=tuple(
            (product_id, position)
            for position, product_id in enumerate(ranked_product_ids)
        ),
        pairwise_preferences=tuple(
            (ranked_product_ids[first], ranked_product_ids[second])
            for first in range(len(ranked_product_ids) - 1)
            for second in range(first + 1, len(ranked_product_ids))
        ),
        rewards=tuple(
            (product_id, 1.0 - rank / last_index)
            for rank, product_id in enumerate(ranked_product_ids)
        ),
    )


def test_initialize_creates_zero_preference(
    estimator: PreferenceEstimator,
) -> None:
    result = estimator.initialize(
        user_id="user-1",
        embedding_dimension=3,
    )

    assert result.user_id == "user-1"
    assert result.preference == (0.0, 0.0, 0.0)
    assert result.interaction_count == 0


def test_initialize_defers_weighted_average() -> None:
    estimator = PreferenceEstimator(PreferenceConfig(initialization="weighted_average"))

    result = estimator.initialize(
        user_id="user-1",
        embedding_dimension=3,
    )

    assert result.user_id == "user-1"
    assert result.preference == (0.0, 0.0, 0.0)
    assert result.interaction_count == 0


@pytest.mark.parametrize(
    "embedding_dimension",
    [0, -1, 1.5, True],
)
def test_initialize_rejects_invalid_embedding_dimension(
    estimator: PreferenceEstimator,
    embedding_dimension: int,
) -> None:
    with pytest.raises(ValueError, match="embedding_dimension"):
        estimator.initialize(
            user_id="user-1",
            embedding_dimension=embedding_dimension,
        )


def test_initialize_rejects_empty_user_id(
    estimator: PreferenceEstimator,
) -> None:
    with pytest.raises(ValueError, match="user_id"):
        estimator.initialize(
            user_id=" ",
            embedding_dimension=2,
        )


def test_update_learns_preferred_product(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
    state: UserPreferenceState,
) -> None:
    updated_state = estimator.update(
        state=state,
        feedback=make_feedback(("A", "C")),
        catalog=catalog,
    )

    preferred_score = estimator.score(
        updated_state,
        catalog.get_embedding("A"),
    )
    less_preferred_score = estimator.score(
        updated_state,
        catalog.get_embedding("C"),
    )

    assert preferred_score > less_preferred_score
    assert updated_state.interaction_count == 1
    assert updated_state.preference is not None


def test_update_respects_complete_ranking(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
    state: UserPreferenceState,
) -> None:
    updated_state = estimator.update(
        state=state,
        feedback=make_feedback(("A", "B", "C")),
        catalog=catalog,
    )

    scores = {
        product_id: estimator.score(
            updated_state,
            catalog.get_embedding(product_id),
        )
        for product_id in ("A", "B", "C")
    }

    assert scores["A"] > scores["B"]
    assert scores["B"] > scores["C"]


def test_update_respects_reversed_ranking(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
    state: UserPreferenceState,
) -> None:
    updated_state = estimator.update(
        state=state,
        feedback=make_feedback(("C", "A")),
        catalog=catalog,
    )

    preferred_score = estimator.score(
        updated_state,
        catalog.get_embedding("C"),
    )
    less_preferred_score = estimator.score(
        updated_state,
        catalog.get_embedding("A"),
    )

    assert preferred_score > less_preferred_score


def test_update_preserves_existing_preference(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
) -> None:
    initial_state = UserPreferenceState(
        user_id="user-1",
        preference=(0.5, 0.25),
        interaction_count=3,
    )

    updated_state = estimator.update(
        state=initial_state,
        feedback=make_feedback(("A", "C")),
        catalog=catalog,
    )

    assert updated_state.preference != initial_state.preference
    assert updated_state.interaction_count == 4


def test_update_increments_count_for_single_product(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
    state: UserPreferenceState,
) -> None:
    updated_state = estimator.update(
        state=state,
        feedback=make_feedback(("A",)),
        catalog=catalog,
    )

    assert updated_state.preference == (0.0, 0.0)
    assert updated_state.interaction_count == 1


def test_weighted_average_initialization_uses_ranking_order(
    catalog: MockCatalog,
) -> None:
    estimator = PreferenceEstimator(
        PreferenceConfig(
            learning_rate=0.1,
            optimization_steps=100,
            regularization=0.01,
            initialization="weighted_average",
        )
    )

    embeddings = np.stack(
        [
            catalog.get_embedding("A"),
            catalog.get_embedding("B"),
        ]
    ).astype(np.float64)

    preference = estimator._initialize_preference(embeddings)

    expected = np.array([2.0 / 3.0, 1.0 / 3.0])

    np.testing.assert_allclose(
        preference,
        expected,
        atol=1e-6,
    )


def test_update_rejects_feedback_from_another_user(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
    state: UserPreferenceState,
) -> None:
    with pytest.raises(ValueError, match="user_id"):
        estimator.update(
            state=state,
            feedback=make_feedback(
                ("A", "B"),
                user_id="user-2",
            ),
            catalog=catalog,
        )


def test_update_rejects_preference_dimension_mismatch(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
) -> None:
    state = UserPreferenceState(
        user_id="user-1",
        preference=(0.5, 0.25, 0.1),
    )

    with pytest.raises(ValueError, match="dimension"):
        estimator.update(
            state=state,
            feedback=make_feedback(("A", "B")),
            catalog=catalog,
        )


def test_update_rejects_unknown_product(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
    state: UserPreferenceState,
) -> None:
    with pytest.raises(KeyError, match="unknown product"):
        estimator.update(
            state=state,
            feedback=make_feedback(("A", "UNKNOWN")),
            catalog=catalog,
        )


def test_update_rejects_inconsistent_embedding_dimensions(
    estimator: PreferenceEstimator,
    state: UserPreferenceState,
) -> None:
    invalid_catalog = MockCatalog(
        {
            "A": np.array([1.0, 0.0], dtype=np.float32),
            "B": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        }
    )

    with pytest.raises(ValueError, match="same dimension"):
        estimator.update(
            state=state,
            feedback=make_feedback(("A", "B")),
            catalog=invalid_catalog,
        )


def test_update_rejects_non_finite_embeddings(
    estimator: PreferenceEstimator,
    state: UserPreferenceState,
) -> None:
    invalid_catalog = MockCatalog(
        {
            "A": np.array([1.0, 0.0], dtype=np.float32),
            "B": np.array([np.nan, 1.0], dtype=np.float32),
        }
    )

    with pytest.raises(ValueError, match="finite"):
        estimator.update(
            state=state,
            feedback=make_feedback(("A", "B")),
            catalog=invalid_catalog,
        )


def test_update_rejects_empty_embedding(
    estimator: PreferenceEstimator,
    state: UserPreferenceState,
) -> None:
    invalid_catalog = MockCatalog(
        {
            "A": np.array([], dtype=np.float32),
        }
    )

    with pytest.raises(ValueError, match="non-empty"):
        estimator.update(
            state=state,
            feedback=make_feedback(("A",)),
            catalog=invalid_catalog,
        )


def test_score_returns_dot_product(
    estimator: PreferenceEstimator,
) -> None:
    state = UserPreferenceState(
        user_id="user-1",
        preference=(0.5, 0.25),
    )

    score = estimator.score(
        state,
        np.array([2.0, 4.0], dtype=np.float32),
    )

    assert score == pytest.approx(2.0)


def test_score_rejects_uninitialized_preference(
    estimator: PreferenceEstimator,
) -> None:
    state = UserPreferenceState(user_id="user-1")

    with pytest.raises(ValueError, match="not been initialized"):
        estimator.score(
            state,
            np.array([1.0, 0.0], dtype=np.float32),
        )


def test_score_rejects_dimension_mismatch(
    estimator: PreferenceEstimator,
) -> None:
    state = UserPreferenceState(
        user_id="user-1",
        preference=(0.5, 0.25),
    )

    with pytest.raises(ValueError, match="dimension"):
        estimator.score(
            state,
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )


def test_score_rejects_non_finite_embedding(
    estimator: PreferenceEstimator,
) -> None:
    state = UserPreferenceState(
        user_id="user-1",
        preference=(0.5, 0.25),
    )

    with pytest.raises(ValueError, match="finite"):
        estimator.score(
            state,
            np.array([np.nan, 0.0], dtype=np.float32),
        )


def test_update_consumes_pairwise_preferences_from_feedback(
    estimator: PreferenceEstimator,
    catalog: MockCatalog,
    state: UserPreferenceState,
) -> None:
    """The estimator must learn from the pairs it is given, not recompute them."""
    forward = make_feedback(("A", "C"))
    reversed_pairs = ProcessedFeedback(
        feedback=forward.feedback,
        displayed_positions=forward.displayed_positions,
        pairwise_preferences=(("C", "A"),),
        rewards=forward.rewards,
    )

    learned_forward = estimator.update(state=state, feedback=forward, catalog=catalog)
    learned_reversed = estimator.update(
        state=state,
        feedback=reversed_pairs,
        catalog=catalog,
    )

    assert learned_forward.preference[0] > 0.0
    assert learned_reversed.preference[0] < 0.0


def test_pairwise_logistic_loss_decreases_monotonically(
    catalog: MockCatalog,
) -> None:
    """Gradient steps on fixed pairs must not increase the regularized loss."""
    config = PreferenceConfig(
        learning_rate=0.05,
        optimization_steps=1,
        regularization=0.01,
        initialization="zero",
    )
    estimator = PreferenceEstimator(config)
    pairs = (("A", "B"), ("A", "C"), ("B", "C"))
    differences = np.stack(
        [
            np.asarray(catalog.get_embedding(first), dtype=np.float64)
            - np.asarray(catalog.get_embedding(second), dtype=np.float64)
            for first, second in pairs
        ]
    )

    def loss(weights: NDArray[np.float64]) -> float:
        margins = differences @ weights
        logistic = np.mean(np.logaddexp(0.0, -margins))
        return float(logistic + 0.5 * config.regularization * weights @ weights)

    weights = np.array([0.3, -0.2], dtype=np.float64)
    previous = loss(weights)

    for _ in range(50):
        weights = estimator._optimize(weights, differences).astype(np.float64)
        current = loss(weights)
        assert current <= previous + 1e-12
        previous = current
