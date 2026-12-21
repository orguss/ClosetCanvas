"""Tests for diversity-aware recommendation slate construction."""

from datetime import UTC, datetime

import numpy as np
import pytest

from closet_canvas.recommendation.domain.config import SlateConfig
from closet_canvas.recommendation.domain.policies import (
    GreedyPolicy,
    PolicyContext,
    PolicyScore,
    RandomPolicy,
)
from closet_canvas.recommendation.domain.slate import SlateBuilder
from closet_canvas.recommendation.domain.types import UserPreferenceState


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
        from closet_canvas.recommendation.domain.policies.base import PolicyScore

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

        from closet_canvas.recommendation.domain.policies.base import PolicyScore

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
        from closet_canvas.recommendation.domain.policies.base import PolicyScore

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
        from closet_canvas.recommendation.domain.policies.base import PolicyScore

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
        from closet_canvas.recommendation.domain.policies.base import PolicyScore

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
        from closet_canvas.recommendation.domain.policies.base import PolicyScore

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


class TestStochasticSampling:
    """Softmax sampling with exact, logged propensities (temperature > 0)."""

    @staticmethod
    def _stochastic_builder(seed: int = 0, temperature: float = 1.0) -> SlateBuilder:
        return SlateBuilder(
            config=SlateConfig(
                size=4,
                candidate_pool_size=4,
                diversity_weight=0.0,
                temperature=temperature,
            ),
            seed=seed,
        )

    def test_config_rejects_negative_temperature(self) -> None:
        with pytest.raises(ValueError, match="temperature"):
            SlateConfig(temperature=-0.1)

    def test_slot_probabilities_are_positive_and_sum_to_one(self) -> None:
        probabilities = SlateBuilder.slot_probabilities(
            {"A": 0.9, "B": 0.1, "C": -3.0},
            temperature=0.5,
        )

        assert sum(probabilities.values()) == pytest.approx(1.0)
        assert all(value > 0.0 for value in probabilities.values())

    def test_slot_probabilities_approach_argmax_as_temperature_vanishes(self) -> None:
        probabilities = SlateBuilder.slot_probabilities(
            {"A": 0.9, "B": 0.1, "C": 0.5},
            temperature=1e-3,
        )

        assert probabilities["A"] == pytest.approx(1.0)

    def test_slot_probabilities_require_positive_temperature(self) -> None:
        with pytest.raises(ValueError, match="temperature"):
            SlateBuilder.slot_probabilities({"A": 1.0}, temperature=0.0)

    def test_logged_slate_propensity_is_product_of_slot_probabilities(
        self,
        context: PolicyContext,
    ) -> None:
        slate = self._stochastic_builder().build(GreedyPolicy(), context)

        probabilities = [decision.selection_probability for decision in slate.decisions]

        assert all(0.0 < probability <= 1.0 for probability in probabilities)
        assert slate.propensity == pytest.approx(float(np.prod(probabilities)))

    def test_first_slot_frequencies_match_logged_propensities(
        self,
        context: PolicyContext,
    ) -> None:
        """Chi-square goodness of fit of sampled first slots against softmax."""
        temperature = 0.5
        builder = self._stochastic_builder(seed=7, temperature=temperature)
        scores = GreedyPolicy().score_candidates(context)
        relevance = SlateBuilder.normalize_relevance(
            {score.product_id: score for score in scores}
        )
        expected = SlateBuilder.slot_probabilities(relevance, temperature)

        trials = 4000
        counts = dict.fromkeys(expected, 0)

        for _ in range(trials):
            slate = builder.build(GreedyPolicy(), context)
            first = slate.items[0].product_id
            counts[first] += 1
            assert slate.decisions[0].selection_probability == pytest.approx(
                expected[first]
            )

        chi_square = sum(
            (counts[product_id] - trials * probability) ** 2 / (trials * probability)
            for product_id, probability in expected.items()
        )

        # Chi-square critical value, df = 3, alpha = 0.001 (standard table).
        assert chi_square < 16.266

    def test_random_policy_probabilities_are_respected_when_stochastic(
        self,
        context: PolicyContext,
    ) -> None:
        builder = self._stochastic_builder(seed=3)

        slate = builder.build(RandomPolicy(seed=1), context)

        assert all(
            decision.selection_probability == pytest.approx(1.0 / 4.0)
            for decision in slate.decisions[:1]
        )


class TestRandomPolicySlate:
    def test_random_slots_are_uniform_not_diversity_ordered(self, context) -> None:
        from collections import Counter

        from closet_canvas.recommendation.domain.policies import RandomPolicy

        config = SlateConfig(size=2, candidate_pool_size=4)
        policy = RandomPolicy(seed=0)
        second_slot = Counter(
            SlateBuilder(config=config, seed=seed)
            .build(policy, context)
            .items[1]
            .product_id
            for seed in range(2000)
        )

        # Uniform sampling: every candidate lands in slot 2 about 1/4 of the time.
        for product_id in ("A", "B", "C", "D"):
            assert 0.20 <= second_slot[product_id] / 2000 <= 0.30

    def test_random_slate_propensity_is_exact(self, context) -> None:
        from closet_canvas.recommendation.domain.policies import RandomPolicy

        config = SlateConfig(size=2, candidate_pool_size=4)
        slate = SlateBuilder(config=config, seed=1).build(RandomPolicy(seed=0), context)

        # Sequential uniform sampling without replacement: 1/4 then 1/3.
        assert slate.propensity == pytest.approx(1 / 12)


class TestFirstSlateAndSamplerRegression:
    """Regression: learned-style probabilities must not override the softmax (D1)."""

    def test_sampler_follows_scores_when_policy_marks_probability_one(self) -> None:
        builder = SlateBuilder(
            config=SlateConfig(size=1, candidate_pool_size=3, temperature=0.05),
            seed=0,
        )
        adjusted = {"a": 1.0, "b": 0.0, "c": -1.0}
        scores = {
            product_id: PolicyScore(product_id, value, 0.0, selection_probability=1.0)
            for product_id, value in adjusted.items()
        }
        rng = np.random.default_rng(1)

        picks = [
            builder.select_candidate(adjusted, scores, rng=rng)[0] for _ in range(300)
        ]

        assert set(picks) == {"a"}

    def test_deterministic_flag_takes_argmax_at_positive_temperature(
        self,
        context: PolicyContext,
    ) -> None:
        argmax = SlateBuilder(
            config=SlateConfig(size=4, candidate_pool_size=4, temperature=0.0),
            seed=0,
        ).build(GreedyPolicy(), context, rng=np.random.default_rng(5))
        flagged = SlateBuilder(
            config=SlateConfig(size=4, candidate_pool_size=4, temperature=1.0),
            seed=0,
        ).build(
            GreedyPolicy(),
            context,
            rng=np.random.default_rng(5),
            deterministic=True,
        )

        assert [item.product_id for item in flagged.items] == [
            item.product_id for item in argmax.items
        ]


class TestSlateTemperature:
    """The slate records the softmax temperature it was actually drawn at."""

    def test_argmax_slate_records_zero_whatever_the_configured_temperature(
        self, context: PolicyContext
    ) -> None:
        builder = SlateBuilder(
            SlateConfig(size=2, candidate_pool_size=4, temperature=0.5), seed=1
        )

        slate = builder.build(GreedyPolicy(), context, deterministic=True)

        assert slate.temperature == 0.0

    def test_sampled_slate_records_the_configured_temperature(
        self, context: PolicyContext
    ) -> None:
        builder = SlateBuilder(
            SlateConfig(size=2, candidate_pool_size=4, temperature=0.5), seed=1
        )

        slate = builder.build(GreedyPolicy(), context)

        assert slate.temperature == 0.5

    def test_uniform_random_slate_records_no_temperature(
        self, context: PolicyContext
    ) -> None:
        builder = SlateBuilder(
            SlateConfig(size=2, candidate_pool_size=4, temperature=0.5), seed=1
        )

        slate = builder.build(RandomPolicy(seed=10), context)

        assert slate.temperature is None
