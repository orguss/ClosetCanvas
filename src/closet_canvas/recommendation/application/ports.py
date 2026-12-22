"""What the recommender needs from the place its state is kept."""

from collections.abc import Mapping
from typing import Any, Protocol

from closet_canvas.recommendation.domain.types import (
    Interaction,
    RankingFeedback,
    RecommendationSlate,
    UserPreferenceState,
)


class RecommenderStorage(Protocol):
    """Taste, policy state, slates and rankings. Loads return None for unknown IDs."""

    def load_preference_state(self, user_id: str) -> UserPreferenceState | None: ...

    def save_preference_state(self, state: UserPreferenceState) -> None: ...

    def load_policy_state(
        self, policy_name: str, policy_version: str
    ) -> Mapping[str, Any] | None: ...

    def save_policy_state(
        self, policy_name: str, policy_version: str, state: Mapping[str, Any]
    ) -> None: ...

    def save_slate(
        self, slate: RecommendationSlate, interaction: Interaction
    ) -> None: ...

    def load_recommendation_slate(
        self, recommendation_id: str
    ) -> RecommendationSlate | None: ...

    def load_interaction(self, recommendation_id: str) -> Interaction | None: ...

    def list_interactions(self, user_id: str) -> tuple[Interaction, ...]:
        """Return the slates shown to a user, oldest first."""
        ...

    def load_feedback(self, recommendation_id: str) -> RankingFeedback | None: ...

    def save_feedback_update(
        self,
        feedback: RankingFeedback,
        preference_state: UserPreferenceState,
        policy_name: str,
        policy_version: str,
        policy_state: Mapping[str, Any],
    ) -> None:
        """Save a ranking and what was learned from it, all or nothing."""
        ...
