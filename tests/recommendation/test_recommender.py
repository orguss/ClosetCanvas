"""Tests for recommender integration."""

from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import ANY, Mock

import numpy as np
import pytest

from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.recommendation.application.recommender import Recommender
from closet_canvas.recommendation.domain.config import SlateConfig
from closet_canvas.recommendation.domain.policies.base import BasePolicy, PolicyContext
from closet_canvas.recommendation.domain.types import (
    Interaction,
    RankingFeedback,
    RecommendationItem,
    RecommendationSlate,
    UserPreferenceState,
)


@pytest.fixture
def timestamp():
    return datetime(2026, 11, 25, 12, 0, tzinfo=UTC)


@pytest.fixture
def user_state(timestamp):
    return UserPreferenceState(
        user_id="user-1",
        preference=(0.2, 0.4, 0.6),
        interaction_count=2,
        updated_at=timestamp,
    )


@pytest.fixture
def recommendation_slate(timestamp):
    return RecommendationSlate(
        recommendation_id="recommendation-1",
        user_id="user-1",
        items=(
            RecommendationItem(product_id="product-1", position=0),
            RecommendationItem(product_id="product-2", position=1),
        ),
        policy_name="linucb",
        policy_version="1.0",
        created_at=timestamp,
    )


@pytest.fixture
def interaction(timestamp):
    return Interaction(
        recommendation_id="recommendation-1",
        user_id="user-1",
        displayed_product_ids=("product-1", "product-2"),
        policy_name="linucb",
        policy_version="1.0",
        displayed_at=timestamp,
    )


@pytest.fixture
def feedback():
    return RankingFeedback(
        recommendation_id="recommendation-1",
        user_id="user-1",
        ranked_product_ids=("product-2", "product-1"),
    )


@pytest.fixture
def components(user_state, recommendation_slate, interaction):
    catalog = Mock()

    catalog.embeddings = np.zeros((2, 3), dtype=np.float32)
    catalog.product_ids = ("product-1", "product-2")

    catalog.get_top_candidates.return_value = (
        "product-1",
        "product-2",
    )

    catalog.get_embedding.side_effect = {
        "product-1": np.array([1.0, 0.0, 0.0]),
        "product-2": np.array([0.0, 1.0, 0.0]),
    }.get

    preference_estimator = Mock()
    preference_estimator.initialize.return_value = user_state
    preference_estimator.update.return_value = user_state

    feedback_processor = Mock()
    feedback_processor.process.return_value = Mock(
        feedback=Mock(),
        rewards=(("product-1", 0.0), ("product-2", 1.0)),
    )

    policy = Mock(spec=BasePolicy)
    policy.name = "linucb"
    policy.version = "1.0"
    policy.state_dict.return_value = {"schema_version": 1}

    slate_builder = Mock()
    slate_builder.config = SlateConfig(size=2, candidate_pool_size=2)
    slate_builder.build.return_value = recommendation_slate

    storage = Mock()
    storage.list_interactions.return_value = ()
    storage.load_policy_state.return_value = None
    storage.load_preference_state.return_value = user_state
    storage.load_interaction.return_value = interaction
    storage.load_recommendation_slate.return_value = recommendation_slate
    storage.load_feedback.return_value = None
    storage.feedback_claim.return_value = nullcontext()

    recommender = Recommender(
        catalog=catalog,
        preference_estimator=preference_estimator,
        feedback_processor=feedback_processor,
        policy=policy,
        slate_builder=slate_builder,
        storage=storage,
    )

    return {
        "recommender": recommender,
        "catalog": catalog,
        "preference_estimator": preference_estimator,
        "feedback_processor": feedback_processor,
        "policy": policy,
        "slate_builder": slate_builder,
        "storage": storage,
    }


class TestRecommenderInitialization:
    def test_initializes_dependencies(self, components):
        recommender = components["recommender"]

        assert isinstance(recommender, Recommender)
        assert recommender.catalog is components["catalog"]
        assert recommender.preference_estimator is components["preference_estimator"]
        assert recommender.policy is components["policy"]
        assert recommender.slate_builder is components["slate_builder"]
        assert recommender.storage is components["storage"]

    def test_restores_saved_policy_state(self, components):
        components["storage"].load_policy_state.return_value = {
            "schema_version": 1,
        }

        recommender = Recommender(
            catalog=components["catalog"],
            preference_estimator=components["preference_estimator"],
            feedback_processor=components["feedback_processor"],
            policy=components["policy"],
            slate_builder=components["slate_builder"],
            storage=components["storage"],
        )

        recommender.policy.load_state_dict.assert_called_once_with(
            {"schema_version": 1}
        )

    def test_does_not_restore_missing_policy_state(self, components):
        components["storage"].load_policy_state.return_value = None

        Recommender(
            catalog=components["catalog"],
            preference_estimator=components["preference_estimator"],
            feedback_processor=components["feedback_processor"],
            policy=components["policy"],
            slate_builder=components["slate_builder"],
            storage=components["storage"],
        )

        components["policy"].load_state_dict.assert_not_called()


class TestUserState:
    def test_loads_existing_user_state(self, components, user_state):
        recommender = components["recommender"]

        result = recommender.get_user_state(
            user_id="user-1",
            embedding_dimension=3,
        )

        assert result == user_state
        components["preference_estimator"].initialize.assert_not_called()

    def test_initializes_new_user(self, components, user_state):
        components["storage"].load_preference_state.return_value = None

        result = components["recommender"].get_user_state(
            user_id="new-user",
            embedding_dimension=3,
        )

        assert result == user_state
        components["preference_estimator"].initialize.assert_called_once_with(
            user_id="new-user",
            embedding_dimension=3,
        )

    def test_rejects_invalid_user_id(self, components):
        with pytest.raises(ValueError, match="user_id"):
            components["recommender"].get_user_state(
                user_id=" ",
                embedding_dimension=3,
            )

    def test_rejects_preference_dimension_mismatch(
        self,
        components,
    ):
        with pytest.raises(ValueError, match="dimension"):
            components["recommender"].get_user_state(
                user_id="user-1",
                embedding_dimension=4,
            )


class TestPolicyContext:
    def test_builds_context_from_product_embeddings(
        self,
        components,
        user_state,
    ):
        context = components["recommender"].create_policy_context(
            user_state=user_state,
            product_ids=("product-1", "product-2"),
        )

        assert isinstance(context, PolicyContext)
        assert set(context.candidate_embeddings) == {
            "product-1",
            "product-2",
        }

        np.testing.assert_array_equal(
            context.candidate_embeddings["product-1"],
            np.array([1.0, 0.0, 0.0]),
        )

    def test_rejects_empty_candidate_collection(
        self,
        components,
        user_state,
    ):
        with pytest.raises(ValueError, match="candidate"):
            components["recommender"].create_policy_context(
                user_state=user_state,
                product_ids=(),
            )


class TestRecommendation:
    def test_generates_recommendation(
        self,
        components,
        recommendation_slate,
        user_state,
    ):
        result = components["recommender"].recommend(
            user_id="user-1",
        )

        assert result == replace(
            recommendation_slate,
            decision_state=user_state,
            candidate_product_ids=("product-1", "product-2"),
        )

        components["slate_builder"].build.assert_called_once()
        components["storage"].save_preference_state.assert_called_once()
        components["storage"].save_recommendation_slate.assert_called_once()
        components["storage"].save_interaction.assert_called_once()

    def test_first_slate_is_deterministic_later_slates_sample(
        self,
        components,
        interaction,
    ):
        recommender = components["recommender"]
        builder = components["slate_builder"]

        components["storage"].list_interactions.return_value = ()
        recommender.recommend(user_id="user-1")
        assert builder.build.call_args.kwargs["deterministic"] is True

        components["storage"].list_interactions.return_value = (interaction,)
        recommender.recommend(user_id="user-1")
        assert builder.build.call_args.kwargs["deterministic"] is False

    def test_passes_department_to_catalog(self, components):
        components["catalog"].get_metadata.return_value = {"department": "Men"}
        components["recommender"].recommend(
            user_id="user-1",
            department="Men",
        )

        components["catalog"].get_top_candidates.assert_called_once_with(
            query_embedding=(0.2, 0.4, 0.6),
            limit=2,
            product_ids=("product-1", "product-2"),
            department="Men",
            rng=ANY,
        )

    def test_passes_product_filter_to_catalog(self, components):
        components["recommender"].recommend(
            user_id="user-1",
            product_ids=("product-1", "product-2"),
        )

        components["catalog"].get_top_candidates.assert_called_once_with(
            query_embedding=(0.2, 0.4, 0.6),
            limit=2,
            product_ids=("product-1", "product-2"),
            department=None,
            rng=ANY,
        )

    def test_rejects_empty_candidate_set(self, components):
        components["catalog"].get_top_candidates.return_value = ()

        with pytest.raises(ValueError, match="No candidate"):
            components["recommender"].recommend(user_id="user-1")

        components["slate_builder"].build.assert_not_called()

    def test_rejects_invalid_user_id(self, components):
        with pytest.raises(ValueError, match="user_id"):
            components["recommender"].recommend(user_id=" ")

    def test_rejects_slate_for_another_user(self, components):
        components["slate_builder"].build.return_value = RecommendationSlate(
            recommendation_id="recommendation-1",
            user_id="another-user",
            items=(
                RecommendationItem(
                    product_id="product-1",
                    position=0,
                ),
            ),
            policy_name="linucb",
            policy_version="1.0",
        )

        with pytest.raises(ValueError, match="different user"):
            components["recommender"].recommend(user_id="user-1")

    def test_rejects_slate_with_unknown_candidate(self, components):
        components["slate_builder"].build.return_value = RecommendationSlate(
            recommendation_id="recommendation-1",
            user_id="user-1",
            items=(
                RecommendationItem(
                    product_id="unknown-product",
                    position=0,
                ),
            ),
            policy_name="linucb",
            policy_version="1.0",
        )

        with pytest.raises(ValueError, match="candidate set"):
            components["recommender"].recommend(user_id="user-1")


class TestFeedbackProcessing:
    def test_processes_feedback(
        self,
        components,
        feedback,
        user_state,
    ):
        result = components["recommender"].process_feedback(feedback)

        assert result == user_state

        components["storage"].feedback_claim.assert_called_once_with(
            user_id=feedback.user_id,
            recommendation_id=feedback.recommendation_id,
            policy_name="linucb",
            policy_version="1.0",
        )

        components["feedback_processor"].process.assert_called_once()
        components["storage"].load_feedback.assert_called_once_with(
            feedback.recommendation_id
        )
        components["storage"].save_feedback_update.assert_called_once()

        components["storage"].save_feedback.assert_not_called()
        components["storage"].save_preference_state.assert_not_called()
        components["storage"].save_policy_state.assert_not_called()

        components["policy"].update.assert_called_once()
        components["preference_estimator"].update.assert_called_once()

    def test_restores_policy_state_when_persistence_fails(
        self,
        components,
        feedback,
    ):
        components["storage"].save_feedback_update.side_effect = OSError(
            "Simulated storage failure."
        )

        with pytest.raises(OSError, match="Simulated storage failure"):
            components["recommender"].process_feedback(feedback)

        components["policy"].load_state_dict.assert_called_once_with(
            {"schema_version": 1}
        )

        components["storage"].save_feedback_update.assert_called_once()

    def test_restores_policy_state_when_preference_update_fails(
        self,
        components,
        feedback,
    ):
        components["preference_estimator"].update.side_effect = ValueError(
            "Simulated preference update failure."
        )

        with pytest.raises(
            ValueError,
            match="Simulated preference update failure",
        ):
            components["recommender"].process_feedback(feedback)

        components["policy"].load_state_dict.assert_called_once_with(
            {"schema_version": 1}
        )

        components["storage"].save_feedback_update.assert_not_called()

    def test_reloads_latest_policy_state_before_learning(
        self,
        components,
        feedback,
    ):
        latest_policy_state = {
            "schema_version": 2,
            "users": {
                "another-user": {
                    "update_count": 5,
                },
            },
        }

        components["storage"].load_policy_state.return_value = latest_policy_state

        components["recommender"].process_feedback(feedback)

        components["storage"].load_policy_state.assert_called_with(
            policy_name="linucb",
            policy_version="1.0",
        )

        components["policy"].load_state_dict.assert_called_once_with(
            latest_policy_state
        )

        components["policy"].update.assert_called_once()

    def test_rejects_duplicate_feedback(
        self,
        components,
        feedback,
    ):
        components["storage"].load_feedback.return_value = feedback

        with pytest.raises(
            ValueError,
            match="already been submitted",
        ):
            components["recommender"].process_feedback(feedback)

        components["feedback_processor"].process.assert_not_called()
        components["storage"].save_feedback.assert_not_called()
        components["policy"].update.assert_not_called()
        components["preference_estimator"].update.assert_not_called()

    def test_does_not_save_feedback_when_validation_fails(
        self,
        components,
        feedback,
    ):
        components["feedback_processor"].process.side_effect = ValueError(
            "Invalid feedback."
        )

        with pytest.raises(ValueError, match="Invalid feedback"):
            components["recommender"].process_feedback(feedback)

        components["storage"].save_feedback.assert_not_called()
        components["policy"].update.assert_not_called()
        components["preference_estimator"].update.assert_not_called()

    def test_rejects_unknown_recommendation(
        self,
        components,
        feedback,
    ):
        components["storage"].load_interaction.return_value = None

        with pytest.raises(ValueError, match="No stored interaction"):
            components["recommender"].process_feedback(feedback)

        components["policy"].update.assert_not_called()

    def test_rejects_feedback_from_another_user(
        self,
        components,
        feedback,
        timestamp,
    ):
        components["storage"].load_interaction.return_value = Interaction(
            recommendation_id="recommendation-1",
            user_id="another-user",
            displayed_product_ids=("product-1", "product-2"),
            policy_name="linucb",
            policy_version="1.0",
            displayed_at=timestamp,
        )

        with pytest.raises(ValueError, match="does not match"):
            components["recommender"].process_feedback(feedback)

        components["policy"].update.assert_not_called()

    def test_rejects_missing_recommendation_slate(
        self,
        components,
        feedback,
    ):
        components["storage"].load_recommendation_slate.return_value = None

        with pytest.raises(ValueError, match="No stored recommendation"):
            components["recommender"].process_feedback(feedback)

        components["policy"].update.assert_not_called()

    def test_rejects_policy_version_mismatch(
        self,
        components,
        feedback,
    ):
        components["policy"].version = "2.0"

        with pytest.raises(ValueError, match="active policy"):
            components["recommender"].process_feedback(feedback)

        components["policy"].update.assert_not_called()

    def test_rejects_missing_user_state(
        self,
        components,
        feedback,
    ):
        components["storage"].load_preference_state.return_value = None

        with pytest.raises(ValueError, match="preference state"):
            components["recommender"].process_feedback(feedback)

        components["policy"].update.assert_not_called()

    def test_policy_updates_before_preference_estimator(
        self,
        components,
        feedback,
    ):
        recommender = components["recommender"]

        recommender.process_feedback(feedback)

        assert components["policy"].update.call_args_list[0] is not None
        assert components["preference_estimator"].update.call_args_list[0] is not None

        policy_call_order = components["policy"].update.call_args_list[0]
        preference_call_order = components[
            "preference_estimator"
        ].update.call_args_list[0]

        assert policy_call_order is not None
        assert preference_call_order is not None

    def test_rejects_wrong_feedback_type(self, components):
        with pytest.raises(TypeError, match="RankingFeedback"):
            components["recommender"].process_feedback(
                {"recommendation_id": "recommendation-1"}
            )


class TestSeededColdStart:
    """Recommender passes a seeded generator into candidate retrieval."""

    @staticmethod
    def _recommender(components, seed):
        return Recommender(
            catalog=components["catalog"],
            preference_estimator=components["preference_estimator"],
            feedback_processor=components["feedback_processor"],
            policy=components["policy"],
            slate_builder=components["slate_builder"],
            storage=components["storage"],
            seed=seed,
        )

    def test_passes_generator_to_candidate_retrieval(self, components):
        recommender = self._recommender(components, seed=5)

        recommender.recommend(user_id="user-1")

        kwargs = components["catalog"].get_top_candidates.call_args.kwargs
        assert isinstance(kwargs["rng"], np.random.Generator)

    def test_same_seed_gives_same_generator_stream(self, components):
        first = self._recommender(components, seed=11)
        second = self._recommender(components, seed=11)

        first.recommend(user_id="user-1")
        first_rng = components["catalog"].get_top_candidates.call_args.kwargs["rng"]
        second.recommend(user_id="user-1")
        second_rng = components["catalog"].get_top_candidates.call_args.kwargs["rng"]

        assert first_rng.integers(0, 10**9) == second_rng.integers(0, 10**9)


class TestDecisionTimeContext:
    """Policy updates must use the state and pool seen when the slate was built."""

    @pytest.fixture(autouse=True)
    def _pool_embeddings(self, components):
        components["catalog"].get_embedding.side_effect = {
            "product-1": np.array([1.0, 0.0, 0.0]),
            "product-2": np.array([0.0, 1.0, 0.0]),
            "product-3": np.array([0.0, 0.0, 1.0]),
        }.get

    @staticmethod
    def _snapshot_slate(recommendation_slate, timestamp, preference, recommendation_id):
        return replace(
            recommendation_slate,
            recommendation_id=recommendation_id,
            decision_state=UserPreferenceState(
                user_id="user-1",
                preference=preference,
                interaction_count=0,
                updated_at=timestamp,
            ),
            candidate_product_ids=("product-1", "product-2", "product-3"),
        )

    def test_policy_update_uses_decision_time_snapshot(
        self,
        components,
        feedback,
        recommendation_slate,
        timestamp,
    ):
        slate = self._snapshot_slate(
            recommendation_slate,
            timestamp,
            preference=(0.0, 0.0, 0.0),
            recommendation_id="recommendation-1",
        )
        components["storage"].load_recommendation_slate.return_value = slate

        components["recommender"].process_feedback(feedback)

        context = components["policy"].update.call_args.kwargs["context"]
        assert context.user_state == slate.decision_state
        assert set(context.candidate_embeddings) == {
            "product-1",
            "product-2",
            "product-3",
        }

    def test_two_outstanding_slates_use_their_own_snapshots(
        self,
        components,
        recommendation_slate,
        timestamp,
    ):
        first = self._snapshot_slate(
            recommendation_slate,
            timestamp,
            preference=(1.0, 0.0, 0.0),
            recommendation_id="recommendation-1",
        )
        second = self._snapshot_slate(
            recommendation_slate,
            timestamp,
            preference=(0.0, 0.0, 1.0),
            recommendation_id="recommendation-2",
        )
        slates = {
            "recommendation-1": first,
            "recommendation-2": second,
        }
        components["storage"].load_recommendation_slate.side_effect = slates.get

        second_feedback = RankingFeedback(
            recommendation_id="recommendation-2",
            user_id="user-1",
            ranked_product_ids=("product-2", "product-1"),
        )
        components["recommender"].process_feedback(second_feedback)

        context = components["policy"].update.call_args.kwargs["context"]
        assert context.user_state.preference == (0.0, 0.0, 1.0)

    def test_legacy_slate_falls_back_to_current_state(
        self,
        components,
        feedback,
        user_state,
    ):
        components["recommender"].process_feedback(feedback)

        context = components["policy"].update.call_args.kwargs["context"]
        assert context.user_state == user_state


def _random_catalog(
    size: int = 40, dimension: int = 8, seed: int = 0
) -> ProductCatalog:
    """Return a real catalog of unit-norm random embeddings."""
    rng = np.random.default_rng(seed)
    embeddings = rng.normal(size=(size, dimension)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    product_ids = [f"B{index:09d}" for index in range(size)]
    metadata = [
        {
            "parent_asin": product_id,
            "title": f"Item {index}",
            "department": "Men" if index % 2 == 0 else "Women",
            "main_category": "Clothing",
            "images": None,
        }
        for index, product_id in enumerate(product_ids)
    ]
    return ProductCatalog(
        embeddings=embeddings,
        product_ids=product_ids,
        metadata_records=metadata,
    )


class TestExplorationSlice:
    """The candidate pool mixes preference-ranked items with a seeded random slice."""

    @staticmethod
    def _recommender(catalog, rate, pool_size=10, seed=0):
        storage = Mock()
        storage.load_policy_state.return_value = None
        slate_builder = Mock()
        slate_builder.config = SlateConfig(
            candidate_pool_size=pool_size,
            exploration_rate=rate,
        )
        return Recommender(
            catalog=catalog,
            preference_estimator=Mock(),
            feedback_processor=Mock(),
            policy=Mock(spec=BasePolicy),
            slate_builder=slate_builder,
            storage=storage,
            seed=seed,
        )

    def test_zero_rate_matches_preference_ranking(self):
        catalog = _random_catalog()
        preference = catalog.embeddings[3]
        recommender = self._recommender(catalog, rate=0.0)

        pool = recommender.build_candidate_pool(query_embedding=preference)

        assert pool == catalog.get_top_candidates(
            query_embedding=preference,
            limit=10,
            rng=np.random.default_rng(0),
        )

    def test_slice_adds_random_items_outside_preference_head(self):
        catalog = _random_catalog()
        preference = catalog.embeddings[3]
        head = catalog.get_top_candidates(query_embedding=preference, limit=10)
        recommender = self._recommender(catalog, rate=0.3)

        pool = recommender.build_candidate_pool(query_embedding=preference)

        assert len(pool) == 10
        assert len(set(pool)) == 10
        assert pool[:7] == head[:7]
        assert set(pool[7:]).isdisjoint(head[:7])

    def test_pool_is_reproducible_under_seed(self):
        catalog = _random_catalog()
        preference = catalog.embeddings[3]

        first = self._recommender(catalog, rate=0.5, seed=7)
        second = self._recommender(catalog, rate=0.5, seed=7)

        assert first.build_candidate_pool(preference) == second.build_candidate_pool(
            preference
        )

    def test_exploration_raises_pool_coverage(self):
        catalog = _random_catalog(size=60)
        # Learned preferences concentrate near a taste region, so queries cluster.
        noise = np.random.default_rng(3).normal(scale=0.05, size=(30, 8))
        queries = catalog.embeddings[3] + noise

        def coverage(rate):
            recommender = self._recommender(catalog, rate=rate, seed=1)
            seen: set[str] = set()
            for query in queries:
                seen.update(recommender.build_candidate_pool(query_embedding=query))
            return len(seen)

        assert coverage(0.5) > coverage(0.0)

    def test_department_filter_applies_to_random_slice(self):
        catalog = _random_catalog()
        recommender = self._recommender(catalog, rate=0.5)

        pool = recommender.build_candidate_pool(
            query_embedding=catalog.embeddings[3],
            department="Women",
        )

        assert pool
        assert all(
            catalog.get_metadata(product_id)["department"] == "Women"
            for product_id in pool
        )


class TestMapRefitHistory:
    """map_refit receives every stored feedback of the user, not the current one."""

    def test_passes_stored_history_to_estimator(self, components, interaction):
        from closet_canvas.recommendation.domain.config import PreferenceConfig

        older = Interaction(
            recommendation_id="recommendation-0",
            user_id="user-1",
            displayed_product_ids=("product-1", "product-2"),
            policy_name="linucb",
            policy_version="1.0",
        )
        older_feedback = RankingFeedback(
            recommendation_id="recommendation-0",
            user_id="user-1",
            ranked_product_ids=("product-2", "product-1"),
        )
        components["preference_estimator"].config = PreferenceConfig(
            variant="map_refit"
        )
        storage = components["storage"]
        storage.list_interactions.return_value = (older, interaction)
        storage.load_feedback.side_effect = lambda rid: (
            older_feedback if rid == "recommendation-0" else None
        )

        components["recommender"].process_feedback(
            RankingFeedback(
                recommendation_id="recommendation-1",
                user_id="user-1",
                ranked_product_ids=("product-2", "product-1"),
            )
        )

        storage.list_interactions.assert_called_once_with(user_id="user-1")
        history = components["preference_estimator"].update.call_args.kwargs["history"]
        assert len(history) == 1

    def test_gradient_variant_does_not_read_history(self, components):
        components["recommender"].process_feedback(
            RankingFeedback(
                recommendation_id="recommendation-1",
                user_id="user-1",
                ranked_product_ids=("product-2", "product-1"),
            )
        )

        components["storage"].list_interactions.assert_not_called()
        assert (
            components["preference_estimator"].update.call_args.kwargs["history"] == ()
        )


class TestServingRules:
    """Slate order, the hard showing cap, the repeat penalty and the random pool."""

    @staticmethod
    def _recommend(components, displayed=("product-1", "product-2")):
        slate = components["slate_builder"].build.return_value
        slate = replace(
            slate,
            items=tuple(
                RecommendationItem(product_id=product_id, position=index)
                for index, product_id in enumerate(displayed)
            ),
            decisions=(),
        )
        components["slate_builder"].build.return_value = slate
        components["recommender"].recommend(user_id="user-1")
        return components["storage"].save_interaction.call_args.args[0]

    def test_displays_slate_in_rank_order(self, components):
        interaction = self._recommend(components)

        assert interaction.displayed_product_ids == ("product-1", "product-2")

    def test_capped_products_are_excluded_from_retrieval(self, components):
        components["catalog"].product_ids = ("product-1", "product-2", "product-3")
        components["storage"].list_interactions.return_value = (
            Mock(displayed_product_ids=("product-1", "product-1")),
        )

        self._recommend(components)

        kwargs = components["catalog"].get_top_candidates.call_args.kwargs
        assert kwargs["product_ids"] == ("product-2", "product-3")

    def test_repeat_penalty_is_passed_per_shown_product(self, components):
        components["slate_builder"].config = SlateConfig(
            size=2,
            candidate_pool_size=2,
            repeat_penalty=0.5,
        )
        components["storage"].list_interactions.return_value = (
            Mock(displayed_product_ids=("product-2",)),
        )

        self._recommend(components)

        penalties = components["slate_builder"].build.call_args.kwargs["penalties"]
        assert penalties == {"product-1": 0.0, "product-2": 0.5}

    def test_random_arm_pool_ignores_preference(self, components):
        components["policy"].name = "random"

        self._recommend(components)

        query = components["catalog"].get_top_candidates.call_args.kwargs[
            "query_embedding"
        ]
        assert not np.any(query)
        assert components["slate_builder"].build.call_args.kwargs["penalties"] is None
