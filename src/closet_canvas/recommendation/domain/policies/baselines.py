"""Baseline recommendation policies."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

import numpy as np

from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.policies.base import (
    BasePolicy,
    PolicyContext,
    PolicyScore,
)
from closet_canvas.recommendation.domain.types import PolicyDecision


class RandomPolicy(BasePolicy):
    """Select candidates uniformly at random."""

    def __init__(self, seed: int | None = None) -> None:
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError("seed must be a non-negative integer or None")

        self.rng = np.random.default_rng(seed)

    @property
    def name(self) -> str:
        return "random"

    @property
    def version(self) -> str:
        return "1.0"

    def score_candidates(
        self,
        context: PolicyContext,
    ) -> tuple[PolicyScore, ...]:
        """Assign equal selection probabilities to all candidates."""
        product_ids = sorted(context.candidate_embeddings)
        selection_probability = 1.0 / len(product_ids)

        return tuple(
            PolicyScore(
                product_id=product_id,
                expected_reward=0.0,
                uncertainty=0.0,
                selection_probability=selection_probability,
            )
            for product_id in product_ids
        )

    def select_action(
        self,
        context: PolicyContext,
        position: int,
    ) -> PolicyDecision:
        """Select one candidate uniformly at random."""
        scores = self.score_candidates(context)
        selected_index = int(self.rng.integers(len(scores)))

        return self.create_decision(
            score=scores[selected_index],
            position=position,
        )

    def update(
        self,
        feedback: ProcessedFeedback,
        context: PolicyContext,
    ) -> None:
        """Keep the random policy independent of user feedback."""

    def state_dict(self) -> dict[str, object]:
        """Export the random generator state."""
        return {
            "policy_name": self.name,
            "policy_version": self.version,
            "rng_state": deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(
        self,
        state: Mapping[str, object],
    ) -> None:
        """Restore the random generator state."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")

        if state.get("policy_name") != self.name:
            raise ValueError("state belongs to a different policy")

        if state.get("policy_version") != self.version:
            raise ValueError("unsupported policy version")

        rng_state = state.get("rng_state")

        if not isinstance(rng_state, Mapping):
            raise ValueError("rng_state must be a mapping")

        restored_rng = np.random.default_rng()

        try:
            restored_rng.bit_generator.state = deepcopy(dict(rng_state))
        except (TypeError, ValueError, KeyError, OverflowError) as error:
            raise ValueError("invalid random generator state") from error

        self.rng = restored_rng


class GreedyPolicy(BasePolicy):
    """Select candidates using the user's current preference vector."""

    @property
    def name(self) -> str:
        return "greedy"

    @property
    def version(self) -> str:
        return "1.0"

    def score_candidates(
        self,
        context: PolicyContext,
    ) -> tuple[PolicyScore, ...]:
        """Score candidates using preference-embedding dot products."""
        preference = np.asarray(context.user_state.preference)

        scores = []

        for product_id in sorted(context.candidate_embeddings):
            embedding = context.candidate_embeddings[product_id]

            with np.errstate(over="ignore", invalid="ignore"):
                expected_reward = float(np.dot(preference, embedding))

            if not np.isfinite(expected_reward):
                raise ValueError(
                    f"expected reward for product {product_id} must be finite"
                )

            scores.append(
                PolicyScore(
                    product_id=product_id,
                    expected_reward=expected_reward,
                    uncertainty=0.0,
                )
            )

        return tuple(scores)

    def select_action(
        self,
        context: PolicyContext,
        position: int,
    ) -> PolicyDecision:
        """Select the candidate with the highest expected reward."""
        scores = self.score_candidates(context)

        selected_score = min(
            scores,
            key=lambda score: (-score.expected_reward, score.product_id),
        )

        decision_score = PolicyScore(
            product_id=selected_score.product_id,
            expected_reward=selected_score.expected_reward,
            uncertainty=selected_score.uncertainty,
            selection_probability=1.0,
        )

        return self.create_decision(
            score=decision_score,
            position=position,
        )

    def update(
        self,
        feedback: ProcessedFeedback,
        context: PolicyContext,
    ) -> None:
        """Keep the greedy policy independent of policy-level feedback updates."""

    def state_dict(self) -> dict[str, object]:
        """Export the greedy policy metadata."""
        return {
            "policy_name": self.name,
            "policy_version": self.version,
        }

    def load_state_dict(
        self,
        state: Mapping[str, object],
    ) -> None:
        """Validate and restore the stateless greedy policy."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")

        if state.get("policy_name") != self.name:
            raise ValueError("state belongs to a different policy")

        if state.get("policy_version") != self.version:
            raise ValueError("unsupported policy version")
