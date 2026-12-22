"""Diagonal BT-UCB: a Bradley-Terry dueling-bandit upper confidence bound policy.

Score for a candidate with embedding e and learned preference p:

    score(e) = p . e + alpha * sqrt(sum_i e_i^2 / A_ii)

where A = lambda * I + sum over compared pairs of p_pair (1 - p_pair) * d d^T, with
d = e_preferred - e_less and p_pair = sigmoid(p . d) at decision time. Only the diagonal
of A is kept, so the state is O(d) per user. The full matrix is the reference method
(Bengs et al., ICML 2022, arXiv:2202.04593); the diagonal is an approximation.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from closet_canvas.recommendation.domain.config import PolicyConfig
from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.policies.base import (
    BasePolicy,
    PolicyContext,
    PolicyScore,
)
from closet_canvas.recommendation.domain.types import PolicyDecision

STATE_SCHEMA_VERSION = 1


class BTUCBPolicy(BasePolicy):
    """Per-user diagonal Bradley-Terry UCB policy."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig(name="btucb")

        if self.config.name != "btucb":
            raise ValueError("BTUCBPolicy requires name='btucb'")

        # user_id -> diagonal of A (positive, starts at the regularization).
        self.diagonals: dict[str, np.ndarray] = {}

    @property
    def name(self) -> str:
        return "btucb"

    @property
    def version(self) -> str:
        return "1.0.0"

    def _diagonal(self, user_id: str, dimension: int) -> np.ndarray:
        if user_id not in self.diagonals:
            self.diagonals[user_id] = np.full(
                dimension, self.config.regularization, dtype=np.float64
            )
        diagonal = self.diagonals[user_id]
        if diagonal.shape != (dimension,):
            raise ValueError("feature dimension does not match the existing user model")
        return diagonal

    def score_candidates(self, context: PolicyContext) -> tuple[PolicyScore, ...]:
        if not isinstance(context, PolicyContext):
            raise TypeError("context must be a PolicyContext")

        preference = np.asarray(context.user_state.preference, dtype=np.float64)
        diagonal = self._diagonal(context.user_state.user_id, preference.shape[0])

        candidate_ids = tuple(context.candidate_embeddings)
        features = np.asarray(
            [context.candidate_embeddings[pid] for pid in candidate_ids],
            dtype=np.float64,
        )
        means = features @ preference
        variances = np.sum(np.square(features) / diagonal, axis=1)
        bonuses = self.config.exploration_coefficient * np.sqrt(
            np.maximum(0.0, variances)
        )

        if not (np.isfinite(means).all() and np.isfinite(bonuses).all()):
            raise FloatingPointError("BT-UCB produced a non-finite candidate score")

        return tuple(
            PolicyScore(
                product_id=pid,
                expected_reward=float(mean),
                uncertainty=float(bonus),
            )
            for pid, mean, bonus in zip(candidate_ids, means, bonuses, strict=True)
        )

    def select_action(self, context: PolicyContext, position: int) -> PolicyDecision:
        if isinstance(position, bool) or not isinstance(position, (int, np.integer)):
            raise TypeError("position must be an integer")
        if position < 0:
            raise ValueError("position must be non-negative")

        scores = self.score_candidates(context)
        if not scores:
            raise ValueError("cannot select an action without candidates")

        # Ties go to the smallest product ID, as in LinUCB, so the choice is reproducible.
        best = max(score.expected_reward + score.uncertainty for score in scores)
        selected = min(
            (s for s in scores if s.expected_reward + s.uncertainty >= best - 1e-12),
            key=lambda s: s.product_id,
        )
        return PolicyDecision(
            product_id=selected.product_id,
            position=int(position),
            expected_reward=selected.expected_reward,
            uncertainty=selected.uncertainty,
            selection_probability=1.0,
        )

    def update(self, feedback: ProcessedFeedback, context: PolicyContext) -> None:
        if not isinstance(feedback, ProcessedFeedback):
            raise TypeError("feedback must be ProcessedFeedback")
        if not isinstance(context, PolicyContext):
            raise TypeError("context must be a PolicyContext")
        user_id = context.user_state.user_id
        if feedback.feedback.user_id != user_id:
            raise ValueError("feedback user_id does not match the policy context")

        preference = np.asarray(context.user_state.preference, dtype=np.float64)
        updated = self._diagonal(user_id, preference.shape[0]).copy()

        for preferred, less in feedback.pairwise_preferences:
            for product_id in (preferred, less):
                if product_id not in context.candidate_embeddings:
                    raise ValueError(f"feedback contains unknown product {product_id}")
            difference = np.asarray(
                context.candidate_embeddings[preferred], dtype=np.float64
            ) - np.asarray(context.candidate_embeddings[less], dtype=np.float64)
            margin = float(preference @ difference)
            probability = 1.0 / (1.0 + np.exp(-margin))
            updated += probability * (1.0 - probability) * np.square(difference)

        self.diagonals[user_id] = updated

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "policy_name": self.name,
            "policy_version": self.version,
            "exploration_coefficient": self.config.exploration_coefficient,
            "regularization": self.config.regularization,
            "users": {
                user_id: {"a_diagonal": diagonal.tolist()}
                for user_id, diagonal in self.diagonals.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        if set(state) != {
            "schema_version",
            "policy_name",
            "policy_version",
            "exploration_coefficient",
            "regularization",
            "users",
        }:
            raise ValueError("state contains missing or unexpected fields")
        if state["schema_version"] != STATE_SCHEMA_VERSION:
            raise ValueError("unsupported BT-UCB state schema version")
        if state["policy_name"] != self.name or state["policy_version"] != self.version:
            raise ValueError("state belongs to a different policy or version")
        if state["exploration_coefficient"] != self.config.exploration_coefficient:
            raise ValueError(
                "state exploration coefficient does not match configuration"
            )
        if state["regularization"] != self.config.regularization:
            raise ValueError("state regularization does not match configuration")

        loaded: dict[str, np.ndarray] = {}
        for user_id, user_state in state["users"].items():  # type: ignore[union-attr]
            if not isinstance(user_id, str) or not user_id.strip():
                raise ValueError("state contains an invalid user identifier")
            diagonal = np.asarray(user_state["a_diagonal"], dtype=np.float64)
            if (
                diagonal.ndim != 1
                or not np.isfinite(diagonal).all()
                or np.any(diagonal <= 0.0)
            ):
                raise ValueError(
                    f"user model for {user_id} must be a positive diagonal"
                )
            loaded[user_id] = diagonal.copy()
        self.diagonals = loaded
