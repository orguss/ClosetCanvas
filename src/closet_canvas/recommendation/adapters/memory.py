"""Recommender state for simulated users, which lasts as long as the object."""

from collections.abc import Mapping
from typing import Any

from closet_canvas.recommendation.domain.types import (
    Interaction,
    RankingFeedback,
    RecommendationSlate,
    UserPreferenceState,
)


class InMemoryStorage:
    def __init__(self) -> None:
        self._preferences: dict[str, UserPreferenceState] = {}
        self._policies: dict[tuple[str, str], Mapping[str, Any]] = {}
        self._slates: dict[str, RecommendationSlate] = {}
        self._interactions: dict[str, Interaction] = {}
        self._feedbacks: dict[str, RankingFeedback] = {}

    def load_preference_state(self, user_id: str) -> UserPreferenceState | None:
        return self._preferences.get(user_id)

    def save_preference_state(self, state: UserPreferenceState) -> None:
        self._preferences[state.user_id] = state

    def load_policy_state(
        self, policy_name: str, policy_version: str
    ) -> Mapping[str, Any] | None:
        return self._policies.get((policy_name, policy_version))

    def save_policy_state(
        self, policy_name: str, policy_version: str, state: Mapping[str, Any]
    ) -> None:
        self._policies[policy_name, policy_version] = state

    def save_slate(self, slate: RecommendationSlate, interaction: Interaction) -> None:
        self._slates[slate.recommendation_id] = slate
        self._interactions[interaction.recommendation_id] = interaction

    def load_recommendation_slate(
        self, recommendation_id: str
    ) -> RecommendationSlate | None:
        return self._slates.get(recommendation_id)

    def load_interaction(self, recommendation_id: str) -> Interaction | None:
        return self._interactions.get(recommendation_id)

    def list_interactions(self, user_id: str) -> tuple[Interaction, ...]:
        return tuple(i for i in self._interactions.values() if i.user_id == user_id)

    def load_feedback(self, recommendation_id: str) -> RankingFeedback | None:
        return self._feedbacks.get(recommendation_id)

    def save_feedback_update(
        self,
        feedback: RankingFeedback,
        preference_state: UserPreferenceState,
        policy_name: str,
        policy_version: str,
        policy_state: Mapping[str, Any],
    ) -> None:
        self._feedbacks[feedback.recommendation_id] = feedback
        self.save_preference_state(preference_state)
        self.save_policy_state(policy_name, policy_version, policy_state)
