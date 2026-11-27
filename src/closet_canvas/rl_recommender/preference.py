"""User preference estimation from ordinal product rankings."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from numbers import Integral
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from closet_canvas.rl_recommender.config import PreferenceConfig
from closet_canvas.rl_recommender.types import (
    RankingFeedback,
    UserPreferenceState,
)


class EmbeddingCatalog(Protocol):
    """Interface required from a product catalog."""

    def get_embedding(self, product_id: str) -> NDArray[np.float32]:
        """Return the embedding associated with a product ID."""
        ...


class PreferenceEstimator:
    """Estimate user preferences from ranked product feedback."""

    def __init__(
        self,
        config: PreferenceConfig | None = None,
    ) -> None:
        self.config = config or PreferenceConfig()

    def initialize(
        self,
        user_id: str,
        embedding_dimension: int,
    ) -> UserPreferenceState:
        """Create an initial preference state for a user."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")

        if (
            isinstance(embedding_dimension, bool)
            or not isinstance(embedding_dimension, Integral)
            or embedding_dimension <= 0
        ):
            raise ValueError("embedding_dimension must be a positive integer")

        if self.config.initialization not in ("zero", "weighted_average"):
            raise ValueError(
                f"unsupported preference initialization: {self.config.initialization}"
            )

        preference = np.zeros(
            embedding_dimension,
            dtype=np.float32,
        )

        return UserPreferenceState(
            user_id=user_id,
            preference=tuple(preference.tolist()),
        )

    def update(
        self,
        state: UserPreferenceState,
        feedback: RankingFeedback,
        catalog: EmbeddingCatalog,
    ) -> UserPreferenceState:
        """Update a user's preference vector from ranked products."""
        if state.user_id != feedback.user_id:
            raise ValueError("feedback user_id must match the preference state user_id")

        embeddings = self._get_ranked_embeddings(
            feedback.ranked_product_ids,
            catalog,
        )

        if state.preference is None or (
            self.config.initialization == "weighted_average"
            and state.interaction_count == 0
        ):
            preference = self._initialize_preference(embeddings)
        else:
            preference = np.asarray(
                state.preference,
                dtype=np.float64,
            )

            if preference.shape != (embeddings.shape[1],):
                raise ValueError(
                    "preference dimension must match product embedding dimension"
                )

        updated_preference = self._optimize(
            preference=preference,
            embeddings=embeddings,
        )

        return UserPreferenceState(
            user_id=state.user_id,
            preference=tuple(updated_preference.tolist()),
            interaction_count=state.interaction_count + 1,
            updated_at=datetime.now(UTC),
        )

    def score(
        self,
        state: UserPreferenceState,
        embedding: Sequence[float] | NDArray[np.floating],
    ) -> float:
        """Calculate the preference score for a product embedding."""
        if state.preference is None:
            raise ValueError("preference state has not been initialized")

        preference = np.asarray(
            state.preference,
            dtype=np.float64,
        )
        product_embedding = np.asarray(
            embedding,
            dtype=np.float64,
        )

        if product_embedding.ndim != 1:
            raise ValueError("embedding must be a one-dimensional vector")

        if preference.shape != product_embedding.shape:
            raise ValueError("preference dimension must match embedding dimension")

        if not np.isfinite(product_embedding).all():
            raise ValueError("embedding must contain only finite values")

        return float(np.dot(preference, product_embedding))

    def _get_ranked_embeddings(
        self,
        product_ids: tuple[str, ...],
        catalog: EmbeddingCatalog,
    ) -> NDArray[np.float64]:
        """Retrieve and validate embeddings in ranking order."""
        embeddings = [
            np.asarray(
                catalog.get_embedding(product_id),
                dtype=np.float64,
            )
            for product_id in product_ids
        ]

        if not embeddings:
            raise ValueError("feedback must contain at least one product")

        first_shape = embeddings[0].shape

        if len(first_shape) != 1 or first_shape[0] == 0:
            raise ValueError("product embeddings must be non-empty vectors")

        for embedding in embeddings:
            if embedding.shape != first_shape:
                raise ValueError("all product embeddings must have the same dimension")

            if not np.isfinite(embedding).all():
                raise ValueError("product embeddings must contain only finite values")

        return np.stack(embeddings)

    def _initialize_preference(
        self,
        embeddings: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Initialize a preference vector from ranked embeddings."""
        if self.config.initialization == "zero":
            return np.zeros(
                embeddings.shape[1],
                dtype=np.float64,
            )

        if self.config.initialization == "weighted_average":
            weights = np.arange(
                len(embeddings),
                0,
                -1,
                dtype=np.float64,
            )
            weights /= weights.sum()

            return np.average(
                embeddings,
                axis=0,
                weights=weights,
            )

        raise ValueError(
            f"unsupported preference initialization: {self.config.initialization}"
        )

    def _optimize(
        self,
        preference: NDArray[np.float64],
        embeddings: NDArray[np.float64],
    ) -> NDArray[np.float32]:
        """Optimize preferences using pairwise logistic ranking loss."""
        if len(embeddings) < 2:
            return preference.astype(np.float32)

        preferred = []
        less_preferred = []

        for first_index in range(len(embeddings) - 1):
            for second_index in range(
                first_index + 1,
                len(embeddings),
            ):
                preferred.append(embeddings[first_index])
                less_preferred.append(embeddings[second_index])

        differences = np.stack(preferred) - np.stack(less_preferred)

        for _ in range(self.config.optimization_steps):
            margins = differences @ preference

            # sigmoid(-margin), calculated in a numerically stable form.
            pairwise_gradients = np.exp(-np.logaddexp(0.0, margins))

            gradient = -(differences.T @ pairwise_gradients) / len(differences)

            gradient += self.config.regularization * preference

            preference -= self.config.learning_rate * gradient

        return preference.astype(np.float32)
