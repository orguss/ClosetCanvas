"""Tests for ranking feedback processing."""

from __future__ import annotations

import pytest

from closet_canvas.recommendation.domain.config import FeedbackConfig
from closet_canvas.recommendation.domain.feedback import (
    FeedbackProcessor,
    ProcessedFeedback,
)
from closet_canvas.recommendation.domain.types import Interaction, RankingFeedback


@pytest.fixture
def interaction() -> Interaction:
    """Create an interaction containing five displayed products."""
    return Interaction(
        recommendation_id="rec-1",
        user_id="user-1",
        displayed_product_ids=("A", "B", "C", "D", "E"),
        policy_name="greedy",
        policy_version="1",
    )


@pytest.fixture
def feedback() -> RankingFeedback:
    """Create a partial ranking of the displayed products."""
    return RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=("C", "A", "E"),
    )


@pytest.fixture
def processor() -> FeedbackProcessor:
    """Create a processor with default feedback configuration."""
    return FeedbackProcessor()


def test_process_returns_processed_feedback(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    assert isinstance(result, ProcessedFeedback)
    assert result.feedback == feedback


def test_process_preserves_all_display_positions(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    assert result.displayed_positions == (
        ("A", 0),
        ("B", 1),
        ("C", 2),
        ("D", 3),
        ("E", 4),
    )


def test_process_generates_pairwise_preferences(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    assert result.pairwise_preferences == (
        ("C", "A"),
        ("C", "E"),
        ("A", "E"),
    )


def test_pairwise_preferences_preserve_ranking_order(
    processor: FeedbackProcessor,
    interaction: Interaction,
) -> None:
    ranked_feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=("E", "D", "C", "B", "A"),
    )

    result = processor.process(ranked_feedback, interaction)

    assert result.pairwise_preferences[0] == ("E", "D")
    assert result.pairwise_preferences[-1] == ("B", "A")
    assert len(result.pairwise_preferences) == 10


def test_create_pairwise_preferences_directly() -> None:
    result = FeedbackProcessor.create_pairwise_preferences(("C", "A", "E"))

    assert result == (
        ("C", "A"),
        ("C", "E"),
        ("A", "E"),
    )


def test_create_pairwise_preferences_rejects_single_product() -> None:
    with pytest.raises(ValueError, match="at least two ranked products"):
        FeedbackProcessor.create_pairwise_preferences(("A",))


def test_create_pairwise_preferences_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        FeedbackProcessor.create_pairwise_preferences(("A", "B", "A"))


def test_process_generates_normalized_rewards(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    assert result.rewards == (
        ("C", 1.0),
        ("A", 0.5),
        ("E", 0.0),
    )


def test_calculate_rewards_directly() -> None:
    result = FeedbackProcessor.calculate_rewards(("C", "A", "E"))

    assert result == (
        ("C", 1.0),
        ("A", 0.5),
        ("E", 0.0),
    )


def test_calculate_rewards_are_bounded_between_zero_and_one() -> None:
    result = FeedbackProcessor.calculate_rewards(("A", "B", "C", "D", "E"))

    rewards = [reward for _, reward in result]

    assert all(0.0 <= reward <= 1.0 for reward in rewards)
    assert rewards[0] == 1.0
    assert rewards[-1] == 0.0


def test_calculate_rewards_rejects_single_product() -> None:
    with pytest.raises(ValueError, match="at least two ranked products"):
        FeedbackProcessor.calculate_rewards(("A",))


def test_calculate_rewards_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        FeedbackProcessor.calculate_rewards(("A", "B", "A"))


def test_partial_rankings_are_allowed_by_default(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    assert len(result.rewards) == 3
    assert len(result.displayed_positions) == 5


def test_partial_rankings_can_be_disabled(
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    processor = FeedbackProcessor(FeedbackConfig(allow_partial_rankings=False))

    with pytest.raises(ValueError, match="partial rankings are disabled"):
        processor.process(feedback, interaction)


def test_complete_ranking_is_accepted_when_partial_rankings_disabled(
    interaction: Interaction,
) -> None:
    processor = FeedbackProcessor(FeedbackConfig(allow_partial_rankings=False))
    complete_feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=("C", "A", "E", "B", "D"),
    )

    result = processor.process(complete_feedback, interaction)

    assert len(result.rewards) == 5


def test_process_rejects_too_few_ranked_products(
    interaction: Interaction,
) -> None:
    processor = FeedbackProcessor()
    short_feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=("A",),
    )

    with pytest.raises(ValueError, match="at least 2 ranked products"):
        processor.process(short_feedback, interaction)


def test_process_uses_configured_minimum_ranking_length(
    interaction: Interaction,
) -> None:
    processor = FeedbackProcessor(FeedbackConfig(minimum_ranked_items=3))
    short_feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=("A", "B"),
    )

    with pytest.raises(ValueError, match="at least 3 ranked products"):
        processor.process(short_feedback, interaction)


def test_process_rejects_products_not_displayed(
    processor: FeedbackProcessor,
    interaction: Interaction,
) -> None:
    invalid_feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=("A", "UNKNOWN"),
    )

    with pytest.raises(ValueError, match="were not displayed"):
        processor.process(invalid_feedback, interaction)


def test_process_rejects_mismatched_recommendation_id(
    processor: FeedbackProcessor,
    interaction: Interaction,
) -> None:
    invalid_feedback = RankingFeedback(
        recommendation_id="rec-2",
        user_id="user-1",
        ranked_product_ids=("A", "B"),
    )

    with pytest.raises(
        ValueError,
        match="recommendation_id must match interaction",
    ):
        processor.process(invalid_feedback, interaction)


def test_process_rejects_mismatched_user_id(
    processor: FeedbackProcessor,
    interaction: Interaction,
) -> None:
    invalid_feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-2",
        ranked_product_ids=("A", "B"),
    )

    with pytest.raises(
        ValueError,
        match="user_id must match interaction",
    ):
        processor.process(invalid_feedback, interaction)


def test_ranking_feedback_rejects_duplicate_products() -> None:
    with pytest.raises(ValueError, match="unique identifiers"):
        RankingFeedback(
            recommendation_id="rec-1",
            user_id="user-1",
            ranked_product_ids=("A", "B", "A"),
        )


def test_interaction_rejects_duplicate_displayed_products() -> None:
    with pytest.raises(ValueError, match="unique identifiers"):
        Interaction(
            recommendation_id="rec-1",
            user_id="user-1",
            displayed_product_ids=("A", "B", "A"),
            policy_name="greedy",
            policy_version="1",
        )


def test_process_rejects_empty_ranking(
    processor: FeedbackProcessor,
    interaction: Interaction,
) -> None:
    empty_feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=(),
    )

    with pytest.raises(
        ValueError,
        match="at least 2 ranked products",
    ):
        processor.process(empty_feedback, interaction)


def test_process_rejects_empty_displayed_products(
    processor: FeedbackProcessor,
) -> None:
    empty_interaction = Interaction(
        recommendation_id="rec-1",
        user_id="user-1",
        displayed_product_ids=(),
        policy_name="greedy",
        policy_version="1",
    )
    feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=("A", "B"),
    )

    with pytest.raises(
        ValueError,
        match="at least one displayed product",
    ):
        processor.process(feedback, empty_interaction)


def test_get_reward_returns_reward_for_ranked_product(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    assert result.get_reward("C") == 1.0
    assert result.get_reward("A") == 0.5
    assert result.get_reward("E") == 0.0


def test_get_reward_rejects_unranked_product(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    with pytest.raises(KeyError, match="no reward available"):
        result.get_reward("B")


def test_get_display_position_returns_original_position(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    assert result.get_display_position("A") == 0
    assert result.get_display_position("C") == 2
    assert result.get_display_position("E") == 4


def test_get_display_position_supports_unranked_displayed_product(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    assert result.get_display_position("B") == 1


def test_get_display_position_rejects_unknown_product(
    processor: FeedbackProcessor,
    feedback: RankingFeedback,
    interaction: Interaction,
) -> None:
    result = processor.process(feedback, interaction)

    with pytest.raises(KeyError, match="product was not displayed"):
        result.get_display_position("UNKNOWN")
