"""LinUCB contextual bandit policy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from closet_canvas.rl_recommender.config import PolicyConfig
from closet_canvas.rl_recommender.feedback import ProcessedFeedback
from closet_canvas.rl_recommender.policies.base import (
    BasePolicy,
    PolicyContext,
    PolicyScore,
)
from closet_canvas.rl_recommender.types import PolicyDecision


class LinUCBPolicy(BasePolicy):
    """Per-user linear contextual bandit using the LinUCB algorithm."""

    def __init__(
        self,
        config: PolicyConfig | None = None,
    ) -> None:
        self.config = config or PolicyConfig()

        if self.config.name != "linucb":
            raise ValueError("LinUCBPolicy requires name='linucb'")

        self.models: dict[
            str,
            tuple[np.ndarray, np.ndarray, int],
        ] = {}

    @property
    def name(self) -> str:
        """Return the policy name."""
        return "linucb"

    @property
    def version(self) -> str:
        """Return the policy version."""
        return "1.0.0"

    def get_or_create_user_model(
        self,
        user_id: str,
        feature_dimension: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Retrieve or initialize a user's linear model."""
        if user_id not in self.models:
            matrix = self.config.regularization * np.eye(
                feature_dimension, dtype=np.float64
            )

            vector = np.zeros(feature_dimension, dtype=np.float64)

            self.models[user_id] = (matrix, vector, 0)

        matrix, vector, update_count = self.models[user_id]

        if matrix.shape != (feature_dimension, feature_dimension):
            raise ValueError("feature dimension does not match the existing user model")

        if vector.shape != (feature_dimension,):
            raise ValueError("feature dimension does not match the existing user model")

        return matrix, vector, update_count

    def score_candidates(
        self,
        context: PolicyContext,
    ) -> tuple[PolicyScore, ...]:
        """Calculate expected rewards and uncertainty bonuses."""
        if not isinstance(context, PolicyContext):
            raise TypeError("context must be a PolicyContext")

        user_id = context.user_state.user_id

        feature_dimension = len(context.user_state.preference)

        matrix, vector, _ = self.get_or_create_user_model(
            user_id=user_id,
            feature_dimension=feature_dimension,
        )

        theta = np.linalg.solve(matrix, vector)

        scores: list[PolicyScore] = []

        for product_id, embedding in context.candidate_embeddings.items():
            features = np.asarray(embedding, dtype=np.float64)

            expected_reward = float(np.dot(theta, features))

            solved_features = np.linalg.solve(matrix, features)

            variance = float(np.dot(features, solved_features))

            if not np.isfinite(expected_reward) or not np.isfinite(variance):
                raise FloatingPointError("LinUCB produced a non-finite candidate score")

            standard_deviation = np.sqrt(max(0.0, variance))

            uncertainty_bonus = self.config.exploration_coefficient * standard_deviation

            scores.append(
                PolicyScore(
                    product_id=product_id,
                    expected_reward=expected_reward,
                    uncertainty=float(uncertainty_bonus),
                )
            )

        return tuple(scores)

    def select_action(
        self,
        context: PolicyContext,
        position: int,
    ) -> PolicyDecision:
        """Select the candidate with the highest upper confidence bound."""
        scores = self.score_candidates(context)

        if isinstance(position, bool) or not isinstance(
            position,
            (int, np.integer),
        ):
            raise TypeError("position must be an integer")

        if position < 0:
            raise ValueError("position must be non-negative")

        optimistic_scores = {
            score.product_id: (score.expected_reward + score.uncertainty)
            for score in scores
        }

        maximum_score = max(optimistic_scores.values())

        tied_ids = sorted(
            product_id
            for product_id, score in optimistic_scores.items()
            if np.isclose(
                score,
                maximum_score,
                rtol=1e-12,
                atol=1e-12,
            )
        )

        selected_id = tied_ids[0]

        selected_score = next(
            score for score in scores if score.product_id == selected_id
        )

        return PolicyDecision(
            product_id=selected_id,
            position=int(position),
            expected_reward=selected_score.expected_reward,
            uncertainty=selected_score.uncertainty,
            selection_probability=1.0,
        )

    def update(
        self,
        feedback: ProcessedFeedback,
        context: PolicyContext,
    ) -> None:
        """Update the user's linear model using observed ranking rewards."""
        if not isinstance(feedback, ProcessedFeedback):
            raise TypeError("feedback must be ProcessedFeedback")

        if not isinstance(context, PolicyContext):
            raise TypeError("context must be a PolicyContext")

        user_id = context.user_state.user_id

        if feedback.feedback.user_id != user_id:
            raise ValueError("feedback user_id does not match the policy context")

        if not feedback.rewards:
            raise ValueError("feedback must contain at least one reward")

        candidate_embeddings = context.candidate_embeddings

        validated_rewards: list[tuple[np.ndarray, float]] = []
        observed_ids: set[str] = set()

        for product_id, reward in feedback.rewards:
            if product_id in observed_ids:
                raise ValueError(f"feedback contains duplicate reward for {product_id}")

            observed_ids.add(product_id)

            if product_id not in candidate_embeddings:
                raise ValueError(f"feedback contains unknown product {product_id}")

            if isinstance(reward, (bool, np.bool_)) or not isinstance(
                reward,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError("feedback rewards must be numeric")

            reward_value = float(reward)

            if not np.isfinite(reward_value):
                raise ValueError("feedback rewards must be finite")

            if not 0.0 <= reward_value <= 1.0:
                raise ValueError("feedback rewards must be between 0 and 1")

            features = np.asarray(
                candidate_embeddings[product_id],
                dtype=np.float64,
            )

            validated_rewards.append((features, reward_value))

        feature_dimension = len(context.user_state.preference)

        matrix, vector, update_count = self.get_or_create_user_model(
            user_id=user_id,
            feature_dimension=feature_dimension,
        )

        updated_matrix = matrix.copy()
        updated_vector = vector.copy()

        for features, reward in validated_rewards:
            updated_matrix += np.outer(features, features)
            updated_vector += reward * features

        self.models[user_id] = (
            updated_matrix,
            updated_vector,
            update_count + len(validated_rewards),
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize all user models into a portable state dictionary."""
        users: dict[str, dict[str, Any]] = {}

        for user_id, (matrix, vector, update_count) in self.models.items():
            users[user_id] = {
                "feature_dimension": int(vector.shape[0]),
                "a_matrix": matrix.tolist(),
                "b_vector": vector.tolist(),
                "update_count": update_count,
            }

        return {
            "schema_version": 1,
            "policy_name": self.name,
            "policy_version": self.version,
            "exploration_coefficient": (self.config.exploration_coefficient),
            "regularization": self.config.regularization,
            "users": users,
        }

    def load_state_dict(
        self,
        state: Mapping[str, Any],
    ) -> None:
        """Restore user models from a validated state dictionary."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")

        required_keys = {
            "schema_version",
            "policy_name",
            "policy_version",
            "exploration_coefficient",
            "regularization",
            "users",
        }

        if set(state) != required_keys:
            raise ValueError("state contains missing or unexpected fields")

        if state["schema_version"] != 1:
            raise ValueError("unsupported LinUCB state schema version")

        if state["policy_name"] != self.name:
            raise ValueError("state belongs to a different policy")

        if state["policy_version"] != self.version:
            raise ValueError("unsupported LinUCB policy version")

        if state["exploration_coefficient"] != (self.config.exploration_coefficient):
            raise ValueError(
                "state exploration coefficient does not match configuration"
            )

        if state["regularization"] != self.config.regularization:
            raise ValueError("state regularization does not match configuration")

        users = state["users"]

        if not isinstance(users, Mapping):
            raise TypeError("state users must be a mapping")

        loaded_models: dict[
            str,
            tuple[np.ndarray, np.ndarray, int],
        ] = {}

        for user_id, user_state in users.items():
            if not isinstance(user_id, str) or not user_id.strip():
                raise ValueError("state contains an invalid user identifier")

            if not isinstance(user_state, Mapping):
                raise TypeError("each user model must be a mapping")

            expected_keys = {
                "feature_dimension",
                "a_matrix",
                "b_vector",
                "update_count",
            }

            if set(user_state) != expected_keys:
                raise ValueError(f"user model for {user_id} contains invalid fields")

            dimension = user_state["feature_dimension"]
            update_count = user_state["update_count"]

            if (
                isinstance(dimension, bool)
                or not isinstance(dimension, (int, np.integer))
                or dimension <= 0
            ):
                raise ValueError("feature_dimension must be a positive integer")

            if (
                isinstance(update_count, bool)
                or not isinstance(update_count, (int, np.integer))
                or update_count < 0
            ):
                raise ValueError("update_count must be a non-negative integer")

            try:
                matrix = np.asarray(
                    user_state["a_matrix"],
                    dtype=np.float64,
                )

                vector = np.asarray(
                    user_state["b_vector"],
                    dtype=np.float64,
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"user model for {user_id} contains invalid arrays"
                ) from error

            if matrix.shape != (dimension, dimension):
                raise ValueError(
                    f"user model matrix for {user_id} has an invalid shape"
                )

            if vector.shape != (dimension,):
                raise ValueError(
                    f"user model vector for {user_id} has an invalid shape"
                )

            if not np.isfinite(matrix).all():
                raise ValueError(
                    f"user model matrix for {user_id} contains non-finite values"
                )

            if not np.isfinite(vector).all():
                raise ValueError(
                    f"user model vector for {user_id} contains non-finite values"
                )

            if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-10):
                raise ValueError(f"user model matrix for {user_id} must be symmetric")

            try:
                np.linalg.cholesky(matrix)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"user model matrix for {user_id} must be positive definite"
                ) from error

            loaded_models[user_id] = (
                matrix.copy(),
                vector.copy(),
                int(update_count),
            )

        self.models = loaded_models
