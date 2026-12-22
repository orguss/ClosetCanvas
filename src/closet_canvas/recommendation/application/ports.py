"""What the recommender and its sessions need from the place their state is kept."""

from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import Any, Protocol

from closet_canvas.recommendation.domain.session import Session
from closet_canvas.recommendation.domain.settling import SessionProgress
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


class UnknownSessionError(LookupError):
    """No session has this ID."""


class OpenSession(RecommenderStorage, Protocol):
    """One session, locked. Its changes are saved together when the block ends."""

    @property
    def session(self) -> Session: ...

    def save_picks(self, picks: tuple[str, ...]) -> None: ...

    def record_round(
        self, recommendation_id: str, progress: SessionProgress, no_change: bool
    ) -> None: ...

    def discard_slate(self, recommendation_id: str) -> None: ...

    def end(self, progress: SessionProgress, survey_score: int | None) -> None: ...


class SessionStore(Protocol):
    def create(self, session: Session) -> None: ...

    def open(self, session_id: str) -> AbstractContextManager[OpenSession]:
        """Lock a session. An exception inside the block discards its changes."""
        ...

    def delete(self, session_id: str) -> None:
        """Remove a session with its slates, rankings and survey score."""
        ...
