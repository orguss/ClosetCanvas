"""Tests for diversity-aware recommendation slate construction."""

from datetime import UTC, datetime

import numpy as np
import pytest

from closet_canvas.rl_recommender.config import SlateConfig
from closet_canvas.rl_recommender.policies import (
    GreedyPolicy,
    PolicyContext,
    PolicyScore,
    RandomPolicy,
)
from closet_canvas.rl_recommender.slate import SlateBuilder
from closet_canvas.rl_recommender.types import UserPreferenceState


@pytest.fixture
def user_state() -> UserPreferenceState:
    return UserPreferenceState(
        user_id="user-1",
        preference=np.array([1.0, 0.0, 0.0]),
        interaction_count=3,
        updated_at=datetime.now(UTC),
    )


@pytest.fixture
def candidate_embeddings() -> dict[str, np.ndarray]:
    return {
        "A": np.array([1.0, 0.0, 0.0]),
        "B": np.array([0.0, 1.0, 0.0]),
        "C": np.array([0.5, 0.5, 0.0]),
        "D": np.array([0.0, 0.0, 1.0]),
    }


@pytest.fixture
def context(
    user_state: UserPreferenceState,
    candidate_embeddings: dict[str, np.ndarray],
) -> PolicyContext:
    return PolicyContext(
        user_state=user_state,
        candidate_embeddings=candidate_embeddings,
    )


class TestSlateBuilder:
    def test_builds_slate_with_configured_size(
        self,
        context: PolicyContext,
    ) -> None:
        config = SlateConfig(
            size=3,
            candidate_pool_size=4,
        )
        builder = SlateBuilder(config=config, seed=42)

        slate = builder.build(
            policy=GreedyPolicy(),
            context=context,
        )

        assert len(slate.items) == 3

    def test_slate_contains_unique_products(
        self,
        context: PolicyContext,
    ) -> None:
        builder = SlateBuilder(
            config=SlateConfig(
                size=4,
                candidate_pool_size=4,
            ),
            seed=42,
        )

        slate = builder.build(GreedyPolicy(), context)

        product_ids = [item.product_id for item in slate.items]

        assert len(product_ids) == len(set(product_ids))

    def test_slate_positions_are_contiguous(
        self,
        context: PolicyContext,
    ) -> None:
        builder = SlateBuilder(
            config=SlateConfig(
                size=4,
                candidate_pool_size=4,
            ),
        )

        slate = builder.build(GreedyPolicy(), context)

        assert [item.position for item in slate.items] == [0, 1, 2, 3]

    def test_decisions_match_slate_items(
        self,
        context: PolicyContext,
    ) -> None:
        builder = SlateBuilder(
            config=SlateConfig(
                size=3,
                candidate_pool_size=4,
            ),
        )

        slate = builder.build(GreedyPolicy(), context)

        assert len(slate.decisions) == len(slate.items)

        for item, decision in zip(
            slate.items,
            slate.decisions,
            strict=True,
        ):
            assert item.product_id == decision.product_id
            assert item.position == decision.position

    def test_slate_contains_correct_metadata(
        self,
        context: PolicyContext,
    ) -> None:
        policy = GreedyPolicy()
        builder = SlateBuilder(
            config=SlateConfig(
                size=3,
                candidate_pool_size=4,
            ),
        )

        slate = builder.build(policy, context)

        assert slate.recommendation_id
        assert slate.user_id == "user-1"
        assert slate.policy_name == "greedy"
        assert slate.policy_version == "1.0"

    def test_returns_all_candidates_when_fewer_than_requested(
        self,
        user_state: UserPreferenceState,
    ) -> None:
        context = PolicyContext(
            user_state=user_state,
            candidate_embeddings={
                "A": np.array([1.0, 0.0, 0.0]),
                "B": np.array([0.0, 1.0, 0.0]),
            },
        )

        builder = SlateBuilder(
            config=SlateConfig(
                size=5,
                candidate_pool_size=5,
            ),
        )

        slate = builder.build(GreedyPolicy(), context)

        assert len(slate.items) == 2

    def test_rejects_candidate_pool_larger_than_configuration(
        self,
        context: PolicyContext,
    ) -> None:
        builder = SlateBuilder(
            config=SlateConfig(
                size=2,
                candidate_pool_size=3,
            ),
        )

        with pytest.raises(ValueError, match="candidate_pool_size"):
            builder.build(GreedyPolicy(), context)

    def test_rejects_duplicate_configuration(
        self,
    ) -> None:
        config = SlateConfig(
            size=2,
            candidate_pool_size=2,
            allow_duplicates=True,
        )

        with pytest.raises(ValueError, match="allow_duplicates"):
            SlateBuilder(config=config)

    def test_rejects_invalid_seed(self) -> None:
        with pytest.raises(ValueError, match="seed"):
            SlateBuilder(seed=-1)

    def test_rejects_invalid_policy(
        self,
        context: PolicyContext,
    ) -> None:
        builder = SlateBuilder()

        with pytest.raises(TypeError, match="BasePolicy"):
            builder.build("greedy", context)

    def test_rejects_invalid_context(self) -> None:
        builder = SlateBuilder()

        with pytest.raises(TypeError, match="PolicyContext"):
            builder.build(GreedyPolicy(), {})

    def test_rejects_missing_policy_scores(
        self,
        context: PolicyContext,
    ) -> None:
        from closet_canvas.rl_recommender.policies.base import PolicyScore

        builder = SlateBuilder()

        with pytest.raises(ValueError, match="match the candidate set"):
            builder.validate_scores(
                scores=(
                    PolicyScore(
                        product_id="A",
                        expected_reward=1.0,
                        uncertainty=0.0,
                    ),
                ),
                candidate_ids=set(context.candidate_embeddings),
            )

    def test_rejects_policy_scores_with_missing_candidates(
        self,
        context: PolicyContext,
    ) -> None:
        builder = SlateBuilder()
        policy_scores = GreedyPolicy().score_candidates(context)

        with pytest.raises(ValueError, match="match the candidate set"):
            builder.validate_scores(
                scores=policy_scores[:-1],
                candidate_ids=set(context.candidate_embeddings),
            )

    def test_rejects_policy_scores_with_unexpected_candidates(
        self,
    ) -> None:
        builder = SlateBuilder()

        from closet_canvas.rl_recommender.policies.base import PolicyScore

        with pytest.raises(ValueError, match="match the candidate set"):
            builder.validate_scores(
                scores=(
                    PolicyScore(
                        product_id="unexpected",
                        expected_reward=1.0,
                        uncertainty=0.0,
                    ),
                ),
                candidate_ids={"A"},
            )


class TestRelevanceNormalization:
    def test_normalizes_expected_rewards(self) -> None:
        from closet_canvas.rl_recommender.policies.base import PolicyScore

        scores = {
            "A": PolicyScore("A", 10.0, 0.0),
            "B": PolicyScore("B", 5.0, 0.0),
            "C": PolicyScore("C", 0.0, 0.0),
        }

        relevance = SlateBuilder.normalize_relevance(scores)

        assert relevance == {
            "A": pytest.approx(1.0),
            "B": pytest.approx(0.5),
            "C": pytest.approx(0.0),
        }

    def test_normalizes_negative_rewards(self) -> None:
        from closet_canvas.rl_recommender.policies.base import PolicyScore

        scores = {
            "A": PolicyScore("A", -10.0, 0.0),
            "B": PolicyScore("B", -5.0, 0.0),
            "C": PolicyScore("C", 0.0, 0.0),
        }

        relevance = SlateBuilder.normalize_relevance(scores)

        assert relevance == {
            "A": pytest.approx(0.0),
            "B": pytest.approx(0.5),
            "C": pytest.approx(1.0),
        }

    def test_handles_identical_rewards(self) -> None:
        from closet_canvas.rl_recommender.policies.base import PolicyScore

        scores = {
            "A": PolicyScore("A", 2.0, 0.0),
            "B": PolicyScore("B", 2.0, 0.0),
        }

        relevance = SlateBuilder.normalize_relevance(scores)

        assert relevance == {
            "A": 1.0,
            "B": 1.0,
        }

    def test_handles_extreme_finite_rewards(self) -> None:
        from closet_canvas.rl_recommender.policies.base import PolicyScore

        scores = {
            "A": PolicyScore("A", -1e308, 0.0),
            "B": PolicyScore("B", 0.0, 0.0),
            "C": PolicyScore("C", 1e308, 0.0),
        }

        relevance = SlateBuilder.normalize_relevance(scores)

        assert relevance == {
            "A": pytest.approx(0.0),
            "B": pytest.approx(0.5),
            "C": pytest.approx(1.0),
        }

    def test_uncertainty_bonus_affects_relevance(self) -> None:
        scores = {
            "A": PolicyScore(
                product_id="A",
                expected_reward=0.2,
                uncertainty=0.8,
            ),
            "B": PolicyScore(
                product_id="B",
                expected_reward=0.8,
                uncertainty=0.0,
            ),
        }

        relevance = SlateBuilder.normalize_relevance(scores)

        assert relevance["A"] == pytest.approx(1.0)
        assert relevance["B"] == pytest.approx(0.0)
        assert relevance["A"] > relevance["B"]


class TestDiversity:
    def test_cosine_similarity_of_identical_vectors(self) -> None:
        vector = np.array([1.0, 2.0, 3.0])

        similarity = SlateBuilder.cosine_similarity(vector, vector)

        assert similarity == pytest.approx(1.0)

    def test_cosine_similarity_of_orthogonal_vectors(self) -> None:
        first = np.array([1.0, 0.0, 0.0])
        second = np.array([0.0, 1.0, 0.0])

        similarity = SlateBuilder.cosine_similarity(first, second)

        assert similarity == pytest.approx(0.0)

    def test_cosine_similarity_of_opposite_vectors(self) -> None:
        first = np.array([1.0, 0.0, 0.0])
        second = np.array([-1.0, 0.0, 0.0])

        similarity = SlateBuilder.cosine_similarity(first, second)

        assert similarity == pytest.approx(-1.0)

    def test_cosine_similarity_handles_zero_vectors(self) -> None:
        first = np.array([0.0, 0.0, 0.0])
        second = np.array([1.0, 0.0, 0.0])

        similarity = SlateBuilder.cosine_similarity(first, second)

        assert similarity == 0.0

    def test_cosine_similarity_handles_large_vectors(self) -> None:
        first = np.array([1e308, 1e308])
        second = np.array([1e308, 1e308])

        similarity = SlateBuilder.cosine_similarity(first, second)

        assert similarity == pytest.approx(1.0)

    def test_diversity_changes_candidate_selection(
        self,
        user_state: UserPreferenceState,
    ) -> None:
        context = PolicyContext(
            user_state=user_state,
            candidate_embeddings={
                "A": np.array([1.0, 0.0, 0.0]),
                "B": np.array([0.9, 0.435889894, 0.0]),
                "C": np.array([0.0, 1.0, 0.0]),
            },
        )

        builder = SlateBuilder(
            config=SlateConfig(
                size=2,
                candidate_pool_size=3,
                diversity_weight=0.6,
            ),
        )

        slate = builder.build(GreedyPolicy(), context)

        product_ids = [item.product_id for item in slate.items]

        assert product_ids == ["A", "C"]

    def test_zero_diversity_weight_preserves_greedy_ranking(
        self,
        context: PolicyContext,
    ) -> None:
        builder = SlateBuilder(
            config=SlateConfig(
                size=4,
                candidate_pool_size=4,
                diversity_weight=0.0,
            ),
        )

        slate = builder.build(GreedyPolicy(), context)

        product_ids = [item.product_id for item in slate.items]

        assert product_ids == ["A", "C", "B", "D"]


class TestRandomPolicyIntegration:
    def test_random_slate_is_reproducible(
        self,
        context: PolicyContext,
    ) -> None:
        config = SlateConfig(
            size=3,
            candidate_pool_size=4,
            diversity_weight=0.0,
        )

        first_builder = SlateBuilder(config=config, seed=42)
        second_builder = SlateBuilder(config=config, seed=42)

        first_slate = first_builder.build(
            RandomPolicy(seed=10),
            context,
        )
        second_slate = second_builder.build(
            RandomPolicy(seed=10),
            context,
        )

        first_ids = [item.product_id for item in first_slate.items]
        second_ids = [item.product_id for item in second_slate.items]

        assert first_ids == second_ids

    def test_random_policy_records_selection_probabilities(
        self,
        context: PolicyContext,
    ) -> None:
        builder = SlateBuilder(
            config=SlateConfig(
                size=3,
                candidate_pool_size=4,
                diversity_weight=0.0,
            ),
            seed=42,
        )

        slate = builder.build(RandomPolicy(seed=10), context)

        for decision in slate.decisions:
            assert decision.selection_probability is not None
            assert 0.0 < decision.selection_probability <= 1.0
