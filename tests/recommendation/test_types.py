"""Tests for the shared RL recommender data structures."""

from datetime import UTC, datetime

import pytest

from closet_canvas.catalog.domain.product import Product
from closet_canvas.recommendation.domain.types import (
    Interaction,
    PolicyDecision,
    RankingFeedback,
    RecommendationItem,
    RecommendationSlate,
    UserPreferenceState,
)


def test_product_validates_embedding_index() -> None:
    """Reject negative embedding indices."""
    with pytest.raises(ValueError):
        Product(product_id="product-1", embedding_index=-1)


def test_product_copies_metadata() -> None:
    """Prevent changes to the original metadata mapping from affecting a product."""
    metadata = {"category": "shirt"}
    product = Product("product-1", 0, metadata)

    metadata["category"] = "trousers"

    assert product.metadata["category"] == "shirt"


def test_user_preference_state_supports_new_users() -> None:
    """Allow users without an established preference vector."""
    state = UserPreferenceState(user_id="user-1")

    assert state.preference is None
    assert state.interaction_count == 0


def test_user_preference_state_normalizes_preference() -> None:
    """Convert a valid preference sequence into a tuple of floats."""
    state = UserPreferenceState(
        user_id="user-1",
        preference=[0.2, 0.8],
    )

    assert state.preference == (0.2, 0.8)


def test_user_preference_state_rejects_non_finite_values() -> None:
    """Reject invalid values in a preference vector."""
    with pytest.raises(ValueError):
        UserPreferenceState(
            user_id="user-1",
            preference=(0.2, float("nan")),
        )


def test_ranking_feedback_preserves_ranking_order() -> None:
    """Preserve the user's submitted product ranking."""
    feedback = RankingFeedback(
        recommendation_id="recommendation-1",
        user_id="user-1",
        ranked_product_ids=["product-2", "product-1"],
    )

    assert feedback.ranked_product_ids == ("product-2", "product-1")


def test_ranking_feedback_rejects_duplicate_products() -> None:
    """Reject rankings containing the same product more than once."""
    with pytest.raises(ValueError):
        RankingFeedback(
            recommendation_id="recommendation-1",
            user_id="user-1",
            ranked_product_ids=("product-1", "product-1"),
        )


def test_policy_decision_validates_selection_probability() -> None:
    """Require selection probabilities to fall within the inclusive unit interval."""
    with pytest.raises(ValueError):
        PolicyDecision(
            product_id="product-1",
            position=0,
            selection_probability=1.5,
        )


def test_recommendation_slate_accepts_valid_decisions() -> None:
    """Accept decisions matching displayed products and positions."""
    slate = RecommendationSlate(
        recommendation_id="recommendation-1",
        user_id="user-1",
        items=(
            RecommendationItem("product-1", 0),
            RecommendationItem("product-2", 1),
        ),
        policy_name="linucb",
        policy_version="1.0",
        decisions=(
            PolicyDecision("product-1", 0, expected_reward=0.8),
            PolicyDecision("product-2", 1, expected_reward=0.6),
        ),
    )

    assert len(slate.items) == 2
    assert len(slate.decisions) == 2


def test_recommendation_slate_rejects_out_of_range_decisions() -> None:
    """Reject decisions that do not match a displayed slate position."""
    with pytest.raises(ValueError):
        RecommendationSlate(
            recommendation_id="recommendation-1",
            user_id="user-1",
            items=(RecommendationItem("product-1", 0),),
            policy_name="linucb",
            policy_version="1.0",
            decisions=(PolicyDecision("product-1", 1),),
        )


def test_recommendation_slate_rejects_non_contiguous_positions() -> None:
    """Require slate positions to start at zero and remain contiguous."""
    with pytest.raises(ValueError):
        RecommendationSlate(
            recommendation_id="recommendation-1",
            user_id="user-1",
            items=(
                RecommendationItem("product-1", 0),
                RecommendationItem("product-2", 2),
            ),
            policy_name="greedy",
            policy_version="1.0",
        )


def test_interaction_records_displayed_products() -> None:
    """Preserve the exact order of products displayed to the user."""
    interaction = Interaction(
        recommendation_id="recommendation-1",
        user_id="user-1",
        displayed_product_ids=["product-2", "product-1"],
        policy_name="greedy",
        policy_version="1.0",
        displayed_at=datetime.now(UTC),
    )

    assert interaction.displayed_product_ids == ("product-2", "product-1")


def test_interaction_rejects_duplicate_products() -> None:
    """Reject impression records containing duplicate products."""
    with pytest.raises(ValueError):
        Interaction(
            recommendation_id="recommendation-1",
            user_id="user-1",
            displayed_product_ids=("product-1", "product-1"),
            policy_name="greedy",
            policy_version="1.0",
        )


def test_timestamp_must_be_timezone_aware() -> None:
    """Reject naive timestamps that cannot be interpreted unambiguously."""
    with pytest.raises(ValueError):
        UserPreferenceState(
            user_id="user-1",
            updated_at=datetime(2026, 1, 1),
        )


def test_slate_rejects_items_outside_candidate_pool() -> None:
    with pytest.raises(ValueError, match="candidate_product_ids"):
        RecommendationSlate(
            recommendation_id="rec-1",
            user_id="user-1",
            items=(RecommendationItem(product_id="A", position=0),),
            policy_name="greedy",
            policy_version="1",
            candidate_product_ids=("B", "C"),
        )


def test_slate_rejects_decision_state_for_another_user() -> None:
    with pytest.raises(ValueError, match="user_id"):
        RecommendationSlate(
            recommendation_id="rec-1",
            user_id="user-1",
            items=(RecommendationItem(product_id="A", position=0),),
            policy_name="greedy",
            policy_version="1",
            decision_state=UserPreferenceState(
                user_id="user-2",
                preference=(0.1, 0.2),
            ),
        )


def test_slate_validates_propensity_range() -> None:
    with pytest.raises(ValueError, match="propensity"):
        RecommendationSlate(
            recommendation_id="rec-1",
            user_id="user-1",
            items=(RecommendationItem(product_id="A", position=0),),
            policy_name="greedy",
            policy_version="1",
            propensity=1.5,
        )
