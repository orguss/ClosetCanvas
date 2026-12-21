"""Common interface and shared structures for recommendation policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.types import (
    PolicyDecision,
    UserPreferenceState,
)


@dataclass(frozen=True, slots=True)
class PolicyContext:
    """User preference and candidate embeddings available to a policy."""

    user_state: UserPreferenceState
    candidate_embeddings: Mapping[str, NDArray[np.generic]]

    def __post_init__(self) -> None:
        if not isinstance(self.user_state, UserPreferenceState):
            raise TypeError("user_state must be a UserPreferenceState")

        if not isinstance(self.candidate_embeddings, Mapping):
            raise TypeError("candidate_embeddings must be a mapping")

        if not self.candidate_embeddings:
            raise ValueError("candidate_embeddings must not be empty")

        preference = np.asarray(self.user_state.preference)

        if preference.ndim != 1 or preference.size == 0:
            raise ValueError("user preference must be a non-empty vector")

        if not np.issubdtype(preference.dtype, np.number) or np.issubdtype(
            preference.dtype, np.complexfloating
        ):
            raise ValueError("user preference must contain real numeric values")

        if not np.isfinite(preference).all():
            raise ValueError("user preference must contain finite values")

        normalized_embeddings: dict[str, NDArray[np.generic]] = {}

        for product_id, embedding in self.candidate_embeddings.items():
            if not isinstance(product_id, str) or not product_id.strip():
                raise ValueError("candidate product IDs must be non-empty strings")

            vector = np.asarray(embedding)

            if vector.ndim != 1 or vector.size == 0:
                raise ValueError(
                    f"embedding for product {product_id} must be a non-empty vector"
                )

            if not np.issubdtype(vector.dtype, np.number) or np.issubdtype(
                vector.dtype, np.complexfloating
            ):
                raise ValueError(
                    f"embedding for product {product_id} "
                    "must contain real numeric values"
                )

            if vector.shape != preference.shape:
                raise ValueError(
                    f"embedding dimension for product {product_id} "
                    "must match the user preference dimension"
                )

            if not np.isfinite(vector).all():
                raise ValueError(
                    f"embedding for product {product_id} must contain finite values"
                )

            immutable_vector = np.array(vector, copy=True)
            immutable_vector.setflags(write=False)
            normalized_embeddings[product_id] = immutable_vector

        object.__setattr__(
            self,
            "candidate_embeddings",
            MappingProxyType(normalized_embeddings),
        )


@dataclass(frozen=True, slots=True)
class PolicyScore:
    """Policy score and uncertainty for one candidate product."""

    product_id: str
    expected_reward: float
    uncertainty: float
    selection_probability: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.product_id, str) or not self.product_id.strip():
            raise ValueError("product_id must be a non-empty string")

        if isinstance(self.expected_reward, bool) or not isinstance(
            self.expected_reward,
            (int, float, np.integer, np.floating),
        ):
            raise ValueError("expected_reward must be a finite number")

        if not isfinite(float(self.expected_reward)):
            raise ValueError("expected_reward must be a finite number")

        if isinstance(self.uncertainty, bool) or not isinstance(
            self.uncertainty,
            (int, float, np.integer, np.floating),
        ):
            raise ValueError("uncertainty must be a finite non-negative number")

        if not isfinite(float(self.uncertainty)) or self.uncertainty < 0:
            raise ValueError("uncertainty must be finite and non-negative")

        if self.selection_probability is not None:
            probability = self.selection_probability

            if isinstance(probability, bool) or not isinstance(
                probability,
                (int, float, np.integer, np.floating),
            ):
                raise ValueError(
                    "selection_probability must be a number between 0 and 1"
                )

            if not isfinite(float(probability)) or not 0.0 <= probability <= 1.0:
                raise ValueError("selection_probability must be between 0 and 1")

        object.__setattr__(
            self,
            "expected_reward",
            float(self.expected_reward),
        )
        object.__setattr__(
            self,
            "uncertainty",
            float(self.uncertainty),
        )

        if self.selection_probability is not None:
            object.__setattr__(
                self,
                "selection_probability",
                float(self.selection_probability),
            )


class BasePolicy(ABC):
    """Abstract contract for interchangeable recommendation policies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the policy's stable name."""

    @property
    @abstractmethod
    def version(self) -> str:
        """Return the policy implementation version."""

    @abstractmethod
    def score_candidates(
        self,
        context: PolicyContext,
    ) -> tuple[PolicyScore, ...]:
        """Score every candidate in the supplied context."""

    @abstractmethod
    def select_action(
        self,
        context: PolicyContext,
        position: int,
    ) -> PolicyDecision:
        """Select one candidate and return its decision information."""

    @abstractmethod
    def update(
        self,
        feedback: ProcessedFeedback,
        context: PolicyContext,
    ) -> None:
        """Update policy parameters using processed user feedback."""

    @abstractmethod
    def state_dict(self) -> dict[str, object]:
        """Return the policy state required to restore its parameters."""

    @abstractmethod
    def load_state_dict(
        self,
        state: Mapping[str, object],
    ) -> None:
        """Restore policy parameters from a previously exported state."""

    @staticmethod
    def create_decision(
        score: PolicyScore,
        position: int,
    ) -> PolicyDecision:
        """Convert a candidate score into a positioned policy decision."""
        if not isinstance(score, PolicyScore):
            raise TypeError("score must be a PolicyScore")

        return PolicyDecision(
            product_id=score.product_id,
            position=position,
            expected_reward=score.expected_reward,
            uncertainty=score.uncertainty,
            selection_probability=score.selection_probability,
        )
