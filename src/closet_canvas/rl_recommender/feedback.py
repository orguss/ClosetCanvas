"""Validation and processing of user ranking feedback."""

from __future__ import annotations

from dataclasses import dataclass

from closet_canvas.rl_recommender.config import FeedbackConfig
from closet_canvas.rl_recommender.types import Interaction, RankingFeedback

type ProductPair = tuple[str, str]
type ProductReward = tuple[str, float]
type ProductPosition = tuple[str, int]


@dataclass(frozen=True, slots=True)
class ProcessedFeedback:
    """Validated feedback and its derived learning signals."""

    feedback: RankingFeedback
    displayed_positions: tuple[ProductPosition, ...]
    pairwise_preferences: tuple[ProductPair, ...]
    rewards: tuple[ProductReward, ...]

    def get_reward(self, product_id: str) -> float:
        """Return the derived reward for a ranked product."""
        for ranked_product_id, reward in self.rewards:
            if ranked_product_id == product_id:
                return reward

        raise KeyError(f"no reward available for product: {product_id}")

    def get_display_position(self, product_id: str) -> int:
        """Return the original zero-based display position."""
        for displayed_product_id, position in self.displayed_positions:
            if displayed_product_id == product_id:
                return position

        raise KeyError(f"product was not displayed: {product_id}")


class FeedbackProcessor:
    """Validate rankings and derive preference and reward signals."""

    def __init__(
        self,
        config: FeedbackConfig | None = None,
    ) -> None:
        self.config = config if config is not None else FeedbackConfig()

    def process(
        self,
        feedback: RankingFeedback,
        interaction: Interaction,
    ) -> ProcessedFeedback:
        """Validate feedback and generate learning signals."""
        self.validate_interaction(interaction)
        self.validate_feedback_identity(feedback, interaction)

        displayed_ids = interaction.displayed_product_ids
        ranked_ids = feedback.ranked_product_ids

        self.validate_unique_ids(displayed_ids, "displayed product IDs")
        self.validate_unique_ids(ranked_ids, "ranked product IDs")
        self.validate_ranked_products(ranked_ids, displayed_ids)
        self.validate_ranking_length(ranked_ids, displayed_ids)

        displayed_positions = tuple(
            (product_id, position) for position, product_id in enumerate(displayed_ids)
        )

        pairwise_preferences = self.create_pairwise_preferences(ranked_ids)
        rewards = self.calculate_rewards(ranked_ids)

        return ProcessedFeedback(
            feedback=feedback,
            displayed_positions=displayed_positions,
            pairwise_preferences=pairwise_preferences,
            rewards=rewards,
        )

    @staticmethod
    def validate_interaction(interaction: Interaction) -> None:
        """Validate interaction identity and displayed products."""
        if not interaction.recommendation_id:
            raise ValueError("recommendation_id must not be empty")

        if not interaction.user_id:
            raise ValueError("user_id must not be empty")

        if not interaction.displayed_product_ids:
            raise ValueError("interaction must contain at least one displayed product")

        FeedbackProcessor.validate_unique_ids(
            interaction.displayed_product_ids,
            "displayed product IDs",
        )

    @staticmethod
    def validate_feedback_identity(
        feedback: RankingFeedback,
        interaction: Interaction,
    ) -> None:
        """Ensure feedback belongs to the recorded interaction."""
        if feedback.recommendation_id != interaction.recommendation_id:
            raise ValueError("feedback recommendation_id must match interaction")

        if feedback.user_id != interaction.user_id:
            raise ValueError("feedback user_id must match interaction")

    @staticmethod
    def validate_unique_ids(
        product_ids: tuple[str, ...],
        field_name: str,
    ) -> None:
        """Reject empty or duplicate product identifiers."""
        if any(
            not isinstance(product_id, str) or not product_id.strip()
            for product_id in product_ids
        ):
            raise ValueError(f"{field_name} must contain non-empty strings")

        if len(product_ids) != len(set(product_ids)):
            raise ValueError(f"{field_name} must not contain duplicates")

    @staticmethod
    def validate_ranked_products(
        ranked_ids: tuple[str, ...],
        displayed_ids: tuple[str, ...],
    ) -> None:
        """Ensure every ranked product appeared in the interaction."""
        displayed_set = set(displayed_ids)

        unknown_ids = tuple(
            product_id for product_id in ranked_ids if product_id not in displayed_set
        )

        if unknown_ids:
            raise ValueError(
                f"feedback contains products that were not displayed: {unknown_ids}"
            )

    def validate_ranking_length(
        self,
        ranked_ids: tuple[str, ...],
        displayed_ids: tuple[str, ...],
    ) -> None:
        """Validate minimum ranking length and ranking completeness."""
        if len(ranked_ids) < self.config.minimum_ranked_items:
            raise ValueError(
                "feedback must contain at least "
                f"{self.config.minimum_ranked_items} ranked products"
            )

        if not self.config.allow_partial_rankings and len(ranked_ids) != len(
            displayed_ids
        ):
            raise ValueError(
                "partial rankings are disabled. "
                "Feedback must rank every displayed product"
            )

    @staticmethod
    def create_pairwise_preferences(
        ranked_ids: tuple[str, ...],
    ) -> tuple[ProductPair, ...]:
        """Generate all preferred-versus-less-preferred product pairs."""
        FeedbackProcessor.validate_unique_ids(
            ranked_ids,
            "ranked product IDs",
        )

        if len(ranked_ids) < 2:
            raise ValueError(
                "at least two ranked products are required "
                "to generate pairwise preferences"
            )

        return tuple(
            (ranked_ids[first], ranked_ids[second])
            for first in range(len(ranked_ids) - 1)
            for second in range(first + 1, len(ranked_ids))
        )

    @staticmethod
    def calculate_rewards(
        ranked_ids: tuple[str, ...],
    ) -> tuple[ProductReward, ...]:
        """Map ranking positions to normalized rewards in [0, 1]."""
        FeedbackProcessor.validate_unique_ids(
            ranked_ids,
            "ranked product IDs",
        )

        if len(ranked_ids) < 2:
            raise ValueError(
                "at least two ranked products are required "
                "to calculate normalized rewards"
            )

        denominator = len(ranked_ids) - 1

        return tuple(
            (
                product_id,
                1.0 - rank / denominator,
            )
            for rank, product_id in enumerate(ranked_ids)
        )
