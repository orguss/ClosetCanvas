"""User preference estimation from ordinal product rankings."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from numbers import Integral
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from closet_canvas.recommendation.domain.config import PreferenceConfig
from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.types import UserPreferenceState


class EmbeddingCatalog(Protocol):
    """Interface required from a product catalog."""

    def get_embedding(self, product_id: str) -> NDArray[np.float32]:
        """Return the embedding associated with a product ID."""
        ...


class PreferenceEstimator:
    """Bradley-Terry estimator of user preferences from ranked product feedback.

    Each ranking yields pairwise preferences (preferred, less preferred). The
    model maximizes the logistic likelihood of those pairs under a linear
    utility ``utility(product) = preference . embedding`` with L2 regularization.
    """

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
        feedback: ProcessedFeedback,
        catalog: EmbeddingCatalog,
        history: Sequence[ProcessedFeedback] = (),
        pair_weight: float = 1.0,
    ) -> UserPreferenceState:
        """Update a user's preference vector from processed ranking feedback.

        ``history`` holds the user's earlier processed feedback. Only the
        ``map_refit`` variant uses it, so other variants reject it.
        ``pair_weight`` scales this ranking's pairs (1.0 = full, 0.0 = no learning
        step). It applies to the gradient and sgd_decay variants only.
        """
        if not 0.0 <= pair_weight <= 1.0:
            raise ValueError("pair_weight must be between 0 and 1")
        if pair_weight < 1.0 and self.config.variant not in ("gradient", "sgd_decay"):
            raise ValueError("pair_weight below 1 requires gradient or sgd_decay")

        if state.user_id != feedback.feedback.user_id:
            raise ValueError("feedback user_id must match the preference state user_id")

        if history and self.config.variant != "map_refit":
            raise ValueError("history is only used by the map_refit variant")

        ranked_ids = feedback.feedback.ranked_product_ids

        embeddings_by_id = self._get_ranked_embeddings(ranked_ids, catalog)

        if state.preference is None or (
            self.config.initialization == "weighted_average"
            and state.interaction_count == 0
        ):
            preference = self._initialize_preference(
                np.stack([embeddings_by_id[product_id] for product_id in ranked_ids])
            )
        else:
            preference = np.asarray(
                state.preference,
                dtype=np.float64,
            )

            if preference.shape != (embeddings_by_id[ranked_ids[0]].shape[0],):
                raise ValueError(
                    "preference dimension must match product embedding dimension"
                )

        differences = self._pair_differences(
            feedback.pairwise_preferences,
            embeddings_by_id,
        )
        # _optimize updates its input in place, so keep the pre-update vector for the cap.
        previous_preference = preference.copy()

        if pair_weight == 0.0:
            # No learning step for this ranking: keep the preference unchanged.
            updated_preference = preference.astype(np.float32)
        elif self.config.variant == "map_refit":
            updated_preference = self._refit(
                feedback=feedback,
                history=history,
                catalog=catalog,
                dimension=preference.shape[0],
            )
        elif self.config.variant == "sgd_decay":
            updated_preference = self._sgd_step_decay(
                preference=preference,
                differences=differences * pair_weight,
                interaction_count=state.interaction_count,
            )
        else:
            updated_preference = self._optimize(
                preference=preference,
                differences=differences * pair_weight,
                anchor=self._anchor_for(state),
            )

        updated_preference = self._cap_step(
            before=previous_preference,
            after=updated_preference,
            interaction_count=state.interaction_count,
        )

        return UserPreferenceState(
            user_id=state.user_id,
            preference=tuple(updated_preference.tolist()),
            interaction_count=state.interaction_count + 1,
            updated_at=datetime.now(UTC),
            prior=state.prior,
        )

    def _cap_step(
        self,
        before: NDArray[np.float64],
        after: NDArray[np.float32],
        interaction_count: int,
    ) -> NDArray[np.float32]:
        """Limit the L2 size of one ranking's change, after onboarding only.

        Onboarding (interaction_count 0) is the seed step, so it is never capped.
        ``max_step == 0`` disables the cap.
        """
        limit = self.config.max_step
        if limit == 0.0 or interaction_count == 0:
            return after

        step = after.astype(np.float64) - before
        size = float(np.linalg.norm(step))
        if size <= limit:
            return after

        return (before + step * (limit / size)).astype(np.float32)

    def _anchor_for(self, state: UserPreferenceState) -> NDArray[np.float64] | None:
        """Return the onboarding prior that the ridge pulls toward, if enabled."""
        if self.config.prior_strength == 0.0 or state.prior is None:
            return None

        return np.asarray(state.prior, dtype=np.float64)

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
    ) -> dict[str, NDArray[np.float64]]:
        """Retrieve and validate embeddings keyed by product ID."""
        embeddings = {
            product_id: np.asarray(
                catalog.get_embedding(product_id),
                dtype=np.float64,
            )
            for product_id in product_ids
        }

        if not embeddings:
            raise ValueError("feedback must contain at least one product")

        first_shape = next(iter(embeddings.values())).shape

        if len(first_shape) != 1 or first_shape[0] == 0:
            raise ValueError("product embeddings must be non-empty vectors")

        for embedding in embeddings.values():
            if embedding.shape != first_shape:
                raise ValueError("all product embeddings must have the same dimension")

            if not np.isfinite(embedding).all():
                raise ValueError("product embeddings must contain only finite values")

        return embeddings

    @staticmethod
    def _pair_differences(
        pairwise_preferences: tuple[tuple[str, str], ...],
        embeddings_by_id: dict[str, NDArray[np.float64]],
    ) -> NDArray[np.float64]:
        """Return preferred-minus-less-preferred embedding differences."""
        if not pairwise_preferences:
            return np.empty((0, 0), dtype=np.float64)

        return np.stack(
            [
                embeddings_by_id[preferred] - embeddings_by_id[less_preferred]
                for preferred, less_preferred in pairwise_preferences
            ]
        )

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

    def _refit(
        self,
        feedback: ProcessedFeedback,
        history: Sequence[ProcessedFeedback],
        catalog: EmbeddingCatalog,
        dimension: int,
    ) -> NDArray[np.float32]:
        """Fit from zero on every stored pair, including the current feedback."""
        blocks = []

        for item in (*history, feedback):
            embeddings = self._get_ranked_embeddings(
                item.feedback.ranked_product_ids,
                catalog,
            )
            differences = self._pair_differences(item.pairwise_preferences, embeddings)

            if differences.size:
                blocks.append(differences)

        zero = np.zeros(dimension, dtype=np.float64)

        if not blocks:
            return zero.astype(np.float32)

        return self._optimize(
            preference=zero,
            differences=np.concatenate(blocks),
        )

    def _sgd_step_decay(
        self,
        preference: NDArray[np.float64],
        differences: NDArray[np.float64],
        interaction_count: int,
    ) -> NDArray[np.float32]:
        """One pass of per-pair SGD with step learning_rate / (1 + decay * n)."""
        step = self.config.learning_rate / (1.0 + self.config.decay * interaction_count)
        theta = preference.copy()

        for difference in differences:
            margin = float(difference @ theta)
            pairwise_gradient = np.exp(-np.logaddexp(0.0, margin))
            gradient = -pairwise_gradient * difference
            gradient += self.config.regularization * theta
            theta -= step * gradient

        return theta.astype(np.float32)

    def _optimize(
        self,
        preference: NDArray[np.float64],
        differences: NDArray[np.float64],
        anchor: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float32]:
        """Optimize preferences by gradient descent on the pairwise logistic loss.

        With ``anchor`` (the onboarding prior) and ``prior_strength > 0``, the ridge
        pulls toward the anchor instead of zero. Otherwise the ridge is centred at zero.
        """
        if len(differences) == 0:
            return preference.astype(np.float32)

        pull_strength = self.config.prior_strength if anchor is not None else 0.0

        for _ in range(self.config.optimization_steps):
            margins = differences @ preference

            # sigmoid(-margin), calculated in a numerically stable form.
            pairwise_gradients = np.exp(-np.logaddexp(0.0, margins))

            gradient = -(differences.T @ pairwise_gradients) / len(differences)

            if pull_strength > 0.0:
                gradient += pull_strength * (preference - anchor)
            else:
                gradient += self.config.regularization * preference

            preference -= self.config.learning_rate * gradient

        return preference.astype(np.float32)
