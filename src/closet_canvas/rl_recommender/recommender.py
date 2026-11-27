"""High-level orchestration for the Closet Canvas recommender."""

from __future__ import annotations

from collections.abc import Iterable

from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.feedback import FeedbackProcessor
from closet_canvas.rl_recommender.policies.base import BasePolicy, PolicyContext
from closet_canvas.rl_recommender.preference import PreferenceEstimator
from closet_canvas.rl_recommender.slate import SlateBuilder
from closet_canvas.rl_recommender.storage import RecommenderStorage
from closet_canvas.rl_recommender.types import (
    Interaction,
    RankingFeedback,
    RecommendationSlate,
    UserPreferenceState,
)


class Recommender:
    """Coordinate recommendations, feedback, learning, and persistence."""

    def __init__(
        self,
        catalog: ProductCatalog,
        preference_estimator: PreferenceEstimator,
        feedback_processor: FeedbackProcessor,
        policy: BasePolicy,
        slate_builder: SlateBuilder,
        storage: RecommenderStorage,
    ) -> None:
        self.catalog = catalog
        self.preference_estimator = preference_estimator
        self.feedback_processor = feedback_processor
        self.policy = policy
        self.slate_builder = slate_builder
        self.storage = storage

        policy_state = self.storage.load_policy_state(
            policy_name=self.policy.name,
            policy_version=self.policy.version,
        )

        if policy_state is not None:
            self.policy.load_state_dict(policy_state)

    def get_user_state(
        self,
        user_id: str,
        embedding_dimension: int,
    ) -> UserPreferenceState:
        """Load an existing user state or initialize a new one."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        state = self.storage.load_preference_state(user_id)

        if state is not None:
            if len(state.preference) != embedding_dimension:
                raise ValueError(
                    "Stored preference dimension does not match "
                    "the catalog embedding dimension."
                )

            return state

        return self.preference_estimator.initialize(
            user_id=user_id,
            embedding_dimension=embedding_dimension,
        )

    def create_policy_context(
        self,
        user_state: UserPreferenceState,
        product_ids: Iterable[str],
    ) -> PolicyContext:
        """Build a policy context from product embeddings."""

        candidate_embeddings = {}

        for product_id in product_ids:
            candidate_embeddings[product_id] = self.catalog.get_embedding(product_id)

        if not candidate_embeddings:
            raise ValueError("At least one candidate product is required.")

        return PolicyContext(
            user_state=user_state,
            candidate_embeddings=candidate_embeddings,
        )

    def recommend(
        self,
        user_id: str,
        product_ids: Iterable[str] | None = None,
        department: str | None = None,
    ) -> RecommendationSlate:
        """Generate, persist, and return a recommendation slate."""

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        embedding_dimension = self.catalog.embeddings.shape[1]

        user_state = self.get_user_state(
            user_id=user_id,
            embedding_dimension=embedding_dimension,
        )

        candidate_ids = self.catalog.get_top_candidates(
            query_embedding=user_state.preference,
            limit=self.slate_builder.config.candidate_pool_size,
            product_ids=product_ids,
            department=department,
        )

        if not candidate_ids:
            raise ValueError("No candidate products are available.")

        context = self.create_policy_context(
            user_state=user_state,
            product_ids=candidate_ids,
        )

        slate = self.slate_builder.build(
            policy=self.policy,
            context=context,
        )

        if slate.user_id != user_id:
            raise ValueError("Generated recommendation belongs to a different user.")

        displayed_product_ids = tuple(item.product_id for item in slate.items)

        if not displayed_product_ids:
            raise ValueError("The generated recommendation slate is empty.")

        if len(displayed_product_ids) != len(set(displayed_product_ids)):
            raise ValueError(
                "The generated recommendation contains duplicate products."
            )

        if not set(displayed_product_ids).issubset(candidate_ids):
            raise ValueError(
                "The generated slate contains products outside the candidate set."
            )

        interaction = Interaction(
            recommendation_id=slate.recommendation_id,
            user_id=slate.user_id,
            displayed_product_ids=displayed_product_ids,
            policy_name=slate.policy_name,
            policy_version=slate.policy_version,
            displayed_at=slate.created_at,
        )

        self.storage.save_preference_state(user_state)
        self.storage.save_recommendation_slate(slate)
        self.storage.save_interaction(interaction)

        return slate

    def process_feedback(
        self,
        feedback: RankingFeedback,
    ) -> UserPreferenceState:
        """Process feedback under exclusive user and recommendation locks."""

        if not isinstance(feedback, RankingFeedback):
            raise TypeError("feedback must be a RankingFeedback.")

        with self.storage.feedback_claim(
            user_id=feedback.user_id,
            recommendation_id=feedback.recommendation_id,
            policy_name=self.policy.name,
            policy_version=self.policy.version,
        ):
            return self._process_feedback_locked(feedback)

    def _process_feedback_locked(
        self,
        feedback: RankingFeedback,
    ) -> UserPreferenceState:
        """Validate, learn from, and persist feedback while holding its lock."""

        existing_feedback = self.storage.load_feedback(feedback.recommendation_id)

        if existing_feedback is not None:
            raise ValueError(
                "Feedback has already been submitted for this recommendation."
            )

        interaction = self.storage.load_interaction(feedback.recommendation_id)

        if interaction is None:
            raise ValueError("No stored interaction exists for this recommendation.")

        if interaction.user_id != feedback.user_id:
            raise ValueError("Feedback user does not match the recommendation user.")

        slate = self.storage.load_recommendation_slate(feedback.recommendation_id)

        if slate is None:
            raise ValueError("No stored recommendation slate exists for this feedback.")

        if (
            slate.user_id != interaction.user_id
            or slate.policy_name != interaction.policy_name
            or slate.policy_version != interaction.policy_version
        ):
            raise ValueError("Stored recommendation and interaction records disagree.")

        if (
            self.policy.name != interaction.policy_name
            or self.policy.version != interaction.policy_version
        ):
            raise ValueError(
                "The active policy does not match the policy "
                "that generated this recommendation."
            )

        processed_feedback = self.feedback_processor.process(
            feedback=feedback,
            interaction=interaction,
        )

        user_state = self.storage.load_preference_state(feedback.user_id)

        if user_state is None:
            raise ValueError("No stored preference state exists for this user.")

        context = self.create_policy_context(
            user_state=user_state,
            product_ids=interaction.displayed_product_ids,
        )

        previous_policy_state = self.policy.state_dict()

        latest_policy_state = self.storage.load_policy_state(
            policy_name=self.policy.name,
            policy_version=self.policy.version,
        )

        if latest_policy_state is not None:
            self.policy.load_state_dict(latest_policy_state)

        previous_policy_state = self.policy.state_dict()

        try:
            self.policy.update(
                feedback=processed_feedback,
                context=context,
            )

            updated_state = self.preference_estimator.update(
                state=user_state,
                feedback=feedback,
                catalog=self.catalog,
            )

            self.storage.save_feedback_update(
                feedback=feedback,
                preference_state=updated_state,
                policy_name=self.policy.name,
                policy_version=self.policy.version,
                policy_state=self.policy.state_dict(),
            )

        except Exception:
            self.policy.load_state_dict(previous_policy_state)
            raise

        return updated_state
