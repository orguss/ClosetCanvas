"""High-level orchestration for the Closet Canvas recommender."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike

from closet_canvas.catalog import ProductCatalog
from closet_canvas.recommendation.adapters.storage import RecommenderStorage
from closet_canvas.recommendation.domain.feedback import (
    FeedbackProcessor,
    ProcessedFeedback,
)
from closet_canvas.recommendation.domain.onboarding import onboarding_feedback
from closet_canvas.recommendation.domain.policies.base import BasePolicy, PolicyContext
from closet_canvas.recommendation.domain.preference import PreferenceEstimator
from closet_canvas.recommendation.domain.seeding import derive_rng
from closet_canvas.recommendation.domain.slate import SlateBuilder
from closet_canvas.recommendation.domain.strata import assign_strata
from closet_canvas.recommendation.domain.types import (
    Interaction,
    RankingFeedback,
    RecommendationSlate,
    UserPreferenceState,
)


class EligibleCatalogExhaustedError(ValueError):
    """Too few products remain under the showing cap to build a slate."""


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
        seed: int = 0,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")

        self.catalog = catalog
        self.seed = seed
        self.preference_estimator = preference_estimator
        self.feedback_processor = feedback_processor
        self.policy = policy
        self.slate_builder = slate_builder
        self.storage = storage
        self._strata_cache: dict[int, dict[str, int]] = {}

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

    def build_candidate_pool(
        self,
        query_embedding: ArrayLike,
        product_ids: Iterable[str] | None = None,
        department: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[str, ...]:
        """Return the candidate pool: preference matches plus a random slice.

        ``round(exploration_rate * candidate_pool_size)`` slots are drawn
        uniformly from the eligible catalog. The remaining slots are the
        strongest matches to ``query_embedding``. A rate of 0 makes one
        preference-ranked retrieval, the pre-exploration behavior.
        """
        generator = rng if rng is not None else np.random.default_rng(self.seed)
        pool_size = self.slate_builder.config.candidate_pool_size
        strata = self.slate_builder.config.pool_strata
        allowed_ids = None if product_ids is None else tuple(product_ids)

        # The random arm stays a uniform draw, so strata never apply to it.
        if strata > 1 and self.policy.name != "random":
            return self._stratified_pool(
                query_embedding=query_embedding,
                pool_size=pool_size,
                strata=strata,
                allowed_ids=allowed_ids,
                department=department,
                rng=generator,
            )

        explore_count = round(self.slate_builder.config.exploration_rate * pool_size)
        exploit_count = pool_size - explore_count

        ranked = self.catalog.get_top_candidates(
            query_embedding=query_embedding,
            limit=pool_size,
            product_ids=allowed_ids,
            department=department,
            rng=generator,
        )

        if explore_count == 0:
            return ranked

        head = ranked[:exploit_count]
        head_set = set(head)

        random_ids = self.catalog.get_top_candidates(
            query_embedding=np.zeros(
                self.catalog.embeddings.shape[1], dtype=np.float32
            ),
            limit=pool_size,
            product_ids=allowed_ids,
            department=department,
            rng=generator,
        )

        explore = [
            product_id for product_id in random_ids if product_id not in head_set
        ]
        pool = [*head, *explore[:explore_count]]
        pool_set = set(pool)

        # Small catalogs can leave the slice short; fill from the preference ranking.
        for product_id in ranked[exploit_count:]:
            if len(pool) >= pool_size:
                break

            if product_id not in pool_set:
                pool.append(product_id)
                pool_set.add(product_id)

        return tuple(pool)

    def shown_counts(self, user_id: str) -> Counter[str]:
        """Count how often each product was displayed to this user."""
        counts: Counter[str] = Counter()

        for interaction in self.storage.list_interactions(user_id=user_id):
            counts.update(interaction.displayed_product_ids)

        return counts

    def recommend(
        self,
        user_id: str,
        product_ids: Iterable[str] | None = None,
        department: str | None = None,
        display_order: str = "model",
    ) -> RecommendationSlate:
        """Generate, persist, and return a recommendation slate.

        The slate is in rank order, best first. With ``display_order="model"`` the
        user sees that order. With ``"random"`` the user sees a seeded shuffle of the
        same products; the stored slate keeps the model order, and the interaction
        logs the displayed order. Products shown ``max_showings`` times are not
        eligible. Each shown product also loses ``repeat_penalty`` per showing.
        The random arm draws its pool uniformly from the eligible catalog. Its
        preference is still learned, so the logged metrics stay comparable.
        """

        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string.")

        embedding_dimension = self.catalog.embeddings.shape[1]

        user_state = self.get_user_state(
            user_id=user_id,
            embedding_dimension=embedding_dimension,
        )

        config = self.slate_builder.config
        shown = self.shown_counts(user_id)
        base_ids = (
            self.catalog.product_ids if product_ids is None else tuple(product_ids)
        )
        eligible_ids = tuple(
            product_id
            for product_id in base_ids
            if shown.get(product_id, 0) < config.max_showings
            and (
                department is None
                or ProductCatalog.matches_department(
                    self.catalog.get_metadata(product_id),
                    department,
                )
            )
        )

        if len(eligible_ids) < config.size:
            raise EligibleCatalogExhaustedError(
                "Too few eligible products remain for a slate."
            )

        is_random = self.policy.name == "random"
        query = (
            np.zeros(embedding_dimension, dtype=np.float32)
            if is_random
            else user_state.preference
        )
        count = user_state.interaction_count

        candidate_ids = self.build_candidate_pool(
            query_embedding=query,
            product_ids=eligible_ids,
            department=department,
            rng=derive_rng(self.seed, user_id, count, "pool"),
        )

        if not candidate_ids:
            raise ValueError("No candidate products are available.")

        context = self.create_policy_context(
            user_state=user_state,
            product_ids=candidate_ids,
        )

        penalties = self._penalties(
            candidate_ids=candidate_ids,
            shown=shown,
            is_random=is_random,
        )

        # The first slate of a session is the argmax (D1). Later slates sample at
        # the configured temperature, so every later slate logs its propensities.
        slate = self.slate_builder.build(
            policy=self.policy,
            context=context,
            rng=derive_rng(self.seed, user_id, count, "slate"),
            penalties=penalties,
            deterministic=not shown,
        )

        if slate.user_id != user_id:
            raise ValueError("Generated recommendation belongs to a different user.")

        slate_product_ids = tuple(item.product_id for item in slate.items)

        if not set(slate_product_ids).issubset(candidate_ids):
            raise ValueError(
                "The generated slate contains products outside the candidate set."
            )

        displayed_ids = self._display_order(
            slate_product_ids, display_order, user_id, count
        )

        interaction = Interaction(
            recommendation_id=slate.recommendation_id,
            user_id=slate.user_id,
            displayed_product_ids=displayed_ids,
            policy_name=slate.policy_name,
            policy_version=slate.policy_version,
            displayed_at=slate.created_at,
        )

        slate = replace(
            slate,
            decision_state=user_state,
            candidate_product_ids=tuple(candidate_ids),
        )

        self.storage.save_preference_state(user_state)
        self.storage.save_recommendation_slate(slate)
        self.storage.save_interaction(interaction)

        return slate

    def _display_order(
        self,
        product_ids: tuple[str, ...],
        display_order: str,
        user_id: str,
        interaction_count: int,
    ) -> tuple[str, ...]:
        """Return the order the user sees. Shuffling uses its own RNG stream."""
        if display_order == "model":
            return product_ids
        if display_order != "random":
            raise ValueError("display_order must be 'model' or 'random'.")
        rng = derive_rng(self.seed, user_id, interaction_count, "display")
        return tuple(product_ids[index] for index in rng.permutation(len(product_ids)))

    def _stratified_pool(
        self,
        query_embedding: ArrayLike,
        pool_size: int,
        strata: int,
        allowed_ids: tuple[str, ...] | None,
        department: str | None,
        rng: np.random.Generator,
    ) -> tuple[str, ...]:
        """Take the best matches from each catalog stratum, interleaved by rank.

        Each stratum contributes up to ``ceil(pool_size / strata)`` items, so a
        pool cannot collapse into one neighbourhood of the catalog.
        """
        labels = self._stratum_labels(strata)
        per_stratum = math.ceil(pool_size / strata)
        pool_ids = self.catalog.product_ids if allowed_ids is None else allowed_ids

        ranked_by_stratum = []
        for stratum in range(strata):
            members = tuple(pid for pid in pool_ids if labels[pid] == stratum)
            if not members:
                continue
            ranked_by_stratum.append(
                self.catalog.get_top_candidates(
                    query_embedding=query_embedding,
                    limit=per_stratum,
                    product_ids=members,
                    department=department,
                    rng=rng,
                )
            )

        interleaved: list[str] = []
        for rank in range(per_stratum):
            for ranked in ranked_by_stratum:
                if rank < len(ranked):
                    interleaved.append(ranked[rank])

        return tuple(dict.fromkeys(interleaved))[:pool_size]

    def _penalties(
        self,
        candidate_ids: tuple[str, ...],
        shown: Counter,
        is_random: bool,
    ) -> dict[str, float] | None:
        """Soft score penalties: repeats, then overexposed clusters. None if unused."""
        config = self.slate_builder.config
        if is_random:
            return None

        penalties: dict[str, float] = {}
        if config.repeat_penalty > 0.0:
            penalties = {
                product_id: config.repeat_penalty * shown.get(product_id, 0)
                for product_id in candidate_ids
            }

        if config.exposure_penalty > 0.0:
            labels = self._stratum_labels(config.pool_strata)
            exposure: Counter = Counter()
            for product_id, count in shown.items():
                exposure[labels[product_id]] += count
            total = sum(exposure.values())
            if total:
                for product_id in candidate_ids:
                    share = exposure[labels[product_id]] / total
                    penalties[product_id] = (
                        penalties.get(product_id, 0.0) + config.exposure_penalty * share
                    )

        return penalties or None

    def _stratum_labels(self, strata: int) -> dict[str, int]:
        """Cluster labels per product for ``strata`` clusters, cached per count."""
        cache = self._strata_cache
        if strata not in cache:
            labels = assign_strata(self.catalog.embeddings, strata, seed=self.seed)
            cache[strata] = dict(
                zip(self.catalog.product_ids, labels.tolist(), strict=True)
            )
        return cache[strata]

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

    def onboard(
        self,
        user_id: str,
        template_ids: Sequence[str],
        picked_ids: Sequence[str],
    ) -> UserPreferenceState:
        """Seed a new user's preference from onboarding picks. No slate is logged.

        Runs the same policy and preference updates as a ranking, using the pairs
        from ``onboarding_feedback``. Allowed once, before any ranking.
        """
        user_state = self.get_user_state(
            user_id=user_id,
            embedding_dimension=self.catalog.embeddings.shape[1],
        )

        if user_state.interaction_count != 0:
            raise ValueError("onboarding is only allowed before any ranking.")

        processed = onboarding_feedback(user_id, template_ids, picked_ids)
        context = self.create_policy_context(
            user_state=user_state,
            product_ids=template_ids,
        )

        latest_policy_state = self.storage.load_policy_state(
            policy_name=self.policy.name,
            policy_version=self.policy.version,
        )
        if latest_policy_state is not None:
            self.policy.load_state_dict(latest_policy_state)

        previous_policy_state = self.policy.state_dict()

        try:
            self.policy.update(feedback=processed, context=context)
            updated_state = self.preference_estimator.update(
                state=user_state,
                feedback=processed,
                catalog=self.catalog,
            )
            self.storage.save_policy_state(
                policy_name=self.policy.name,
                policy_version=self.policy.version,
                state=self.policy.state_dict(),
            )
            # The onboarding result is the prior every later update may pull toward.
            updated_state = replace(updated_state, prior=updated_state.preference)
            self.storage.save_preference_state(updated_state)
        except Exception:
            self.policy.load_state_dict(previous_policy_state)
            raise

        return updated_state

    def _stored_history(self, user_id: str) -> tuple[ProcessedFeedback, ...]:
        """Return processed feedback already stored for a user.

        The current feedback is not stored yet, so it is never included here.
        """
        history = []

        for interaction in self.storage.list_interactions(user_id=user_id):
            stored = self.storage.load_feedback(interaction.recommendation_id)

            if stored is None:
                continue

            history.append(
                self.feedback_processor.process(
                    feedback=stored,
                    interaction=interaction,
                )
            )

        return tuple(history)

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

        history = (
            self._stored_history(feedback.user_id)
            if self.preference_estimator.config.variant == "map_refit"
            else ()
        )

        user_state = self.storage.load_preference_state(feedback.user_id)

        if user_state is None:
            raise ValueError("No stored preference state exists for this user.")

        # Policy updates use the state and pool recorded at decision time, so
        # feedback on an older slate is not scored against later preferences.
        if slate.decision_state is not None:
            decision_state = slate.decision_state
            pool_ids = slate.candidate_product_ids or interaction.displayed_product_ids
        else:
            decision_state = user_state
            pool_ids = interaction.displayed_product_ids

        context = self.create_policy_context(
            user_state=decision_state,
            product_ids=pool_ids,
        )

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

            displayed_unchanged = (
                tuple(feedback.ranked_product_ids) == interaction.displayed_product_ids
            )
            updated_state = self.preference_estimator.update(
                state=user_state,
                feedback=processed_feedback,
                catalog=self.catalog,
                history=history,
                pair_weight=(
                    self.preference_estimator.config.no_change_weight
                    if displayed_unchanged
                    else 1.0
                ),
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
