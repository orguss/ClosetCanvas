"""Tests for down-weighting rankings that equal the displayed order (C11)."""

from __future__ import annotations

import numpy as np
import pytest

from closet_canvas.recommendation.domain.config import PreferenceConfig
from closet_canvas.recommendation.domain.preference import PreferenceEstimator
from closet_canvas.recommendation.domain.types import UserPreferenceState
from tests.recommendation.test_preference import MockCatalog, make_feedback
from tests.recommendation.test_recommender import (  # noqa: F401 (fixtures)
    components,
    interaction,
    recommendation_slate,
    timestamp,
    user_state,
)


@pytest.fixture
def catalog() -> MockCatalog:
    return MockCatalog(
        {
            "A": np.array([1.0, 0.0], dtype=np.float32),
            "B": np.array([0.0, 1.0], dtype=np.float32),
            "C": np.array([-1.0, 0.0], dtype=np.float32),
        }
    )


@pytest.fixture
def state() -> UserPreferenceState:
    return UserPreferenceState(
        user_id="user-1", preference=(0.0, 0.0), interaction_count=1
    )


def test_full_weight_is_unchanged_behaviour(catalog, state) -> None:
    estimator = PreferenceEstimator(PreferenceConfig())
    feedback = make_feedback(("A", "B", "C"))

    default = estimator.update(state, feedback, catalog)
    explicit = estimator.update(state, feedback, catalog, pair_weight=1.0)

    assert default.preference == explicit.preference


def test_zero_weight_skips_learning_step(catalog, state) -> None:
    estimator = PreferenceEstimator(PreferenceConfig())
    feedback = make_feedback(("A", "B", "C"))

    updated = estimator.update(state, feedback, catalog, pair_weight=0.0)

    assert updated.preference == state.preference
    assert updated.interaction_count == state.interaction_count + 1


def test_half_weight_moves_less_than_full(catalog, state) -> None:
    estimator = PreferenceEstimator(PreferenceConfig())
    feedback = make_feedback(("A", "B", "C"))

    full = np.asarray(estimator.update(state, feedback, catalog).preference)
    half = np.asarray(
        estimator.update(state, feedback, catalog, pair_weight=0.5).preference
    )

    assert np.linalg.norm(half) < np.linalg.norm(full)
    assert np.linalg.norm(half) > 0.0


def test_config_rejects_weight_outside_unit_interval() -> None:
    with pytest.raises(ValueError):
        PreferenceConfig(no_change_weight=1.5)


def test_config_rejects_reduced_weight_for_map_refit() -> None:
    with pytest.raises(ValueError, match="no_change_weight"):
        PreferenceConfig(variant="map_refit", no_change_weight=0.5)


def test_update_rejects_reduced_weight_for_map_refit(catalog, state) -> None:
    estimator = PreferenceEstimator(PreferenceConfig(variant="map_refit"))

    with pytest.raises(ValueError, match="pair_weight"):
        estimator.update(state, make_feedback(("A", "B")), catalog, pair_weight=0.5)


class TestRecommenderWiring:
    """Recommender passes pair_weight based on whether the ranking changed."""

    @pytest.fixture
    def parts(self, components):  # noqa: F811 (pytest fixture injection)
        from closet_canvas.recommendation.domain.config import (
            PreferenceConfig as Config,
        )

        components["preference_estimator"].config = Config(no_change_weight=0.0)
        return components

    def _submit(self, parts, ranked: tuple[str, str]):
        from closet_canvas.recommendation.domain.types import RankingFeedback

        recommender = parts["recommender"]
        return recommender.process_feedback(
            RankingFeedback(
                recommendation_id="recommendation-1",
                user_id="user-1",
                ranked_product_ids=ranked,
            )
        )

    def test_unchanged_ranking_gets_no_change_weight(self, parts) -> None:
        self._submit(parts, ("product-1", "product-2"))

        kwargs = parts["preference_estimator"].update.call_args.kwargs
        assert kwargs["pair_weight"] == 0.0

    def test_changed_ranking_gets_full_weight(self, parts) -> None:
        self._submit(parts, ("product-2", "product-1"))

        kwargs = parts["preference_estimator"].update.call_args.kwargs
        assert kwargs["pair_weight"] == 1.0
