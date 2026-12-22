"""Tests for baseline recommendation policies."""

from datetime import UTC, datetime

import numpy as np
import pytest

from closet_canvas.recommendation.domain.policies import (
    GreedyPolicy,
    PolicyContext,
    RandomPolicy,
)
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


class TestRandomPolicy:
    def test_policy_metadata(self) -> None:
        policy = RandomPolicy(seed=42)

        assert policy.name == "random"
        assert policy.version == "1.0"

    def test_scores_all_candidates_equally(
        self,
        context: PolicyContext,
    ) -> None:
        policy = RandomPolicy(seed=42)

        scores = policy.score_candidates(context)

        assert len(scores) == 3
        assert {score.expected_reward for score in scores} == {0.0}
        assert {score.uncertainty for score in scores} == {0.0}

        for score in scores:
            assert score.selection_probability == pytest.approx(1.0 / 3.0)

    def test_scores_candidates_in_deterministic_order(
        self,
        context: PolicyContext,
    ) -> None:
        policy = RandomPolicy(seed=42)

        scores = policy.score_candidates(context)

        assert [score.product_id for score in scores] == ["A", "B", "C"]

    def test_selects_only_available_candidates(
        self,
        context: PolicyContext,
    ) -> None:
        policy = RandomPolicy(seed=42)

        decision = policy.select_action(context, position=0)

        assert decision.product_id in context.candidate_embeddings
        assert decision.position == 0
        assert decision.expected_reward == 0.0
        assert decision.uncertainty == 0.0
        assert decision.selection_probability == pytest.approx(1.0 / 3.0)

    def test_seed_produces_reproducible_selections(
        self,
        context: PolicyContext,
    ) -> None:
        first_policy = RandomPolicy(seed=42)
        second_policy = RandomPolicy(seed=42)

        first_selections = [
            first_policy.select_action(context, position=index).product_id
            for index in range(20)
        ]

        second_selections = [
            second_policy.select_action(context, position=index).product_id
            for index in range(20)
        ]

        assert first_selections == second_selections

    def test_state_restores_random_sequence(
        self,
        context: PolicyContext,
    ) -> None:
        original_policy = RandomPolicy(seed=42)

        original_policy.select_action(context, position=0)
        state = original_policy.state_dict()

        expected = [
            original_policy.select_action(context, position=index).product_id
            for index in range(10)
        ]

        restored_policy = RandomPolicy(seed=100)
        restored_policy.load_state_dict(state)

        actual = [
            restored_policy.select_action(context, position=index).product_id
            for index in range(10)
        ]

        assert actual == expected

    @pytest.mark.parametrize("seed", [-1, 1.5, True, "42"])
    def test_rejects_invalid_seed(self, seed: object) -> None:
        with pytest.raises(ValueError, match="seed"):
            RandomPolicy(seed=seed)

    def test_rejects_state_from_different_policy(self) -> None:
        policy = RandomPolicy(seed=42)

        with pytest.raises(ValueError, match="different policy"):
            policy.load_state_dict(
                {
                    "policy_name": "greedy",
                    "policy_version": "1.0",
                    "rng_state": {},
                }
            )

    def test_rejects_invalid_random_generator_state(self) -> None:
        policy = RandomPolicy(seed=42)

        with pytest.raises(ValueError, match="rng_state"):
            policy.load_state_dict(
                {
                    "policy_name": "random",
                    "policy_version": "1.0",
                    "rng_state": "invalid",
                }
            )


class TestGreedyPolicy:
    def test_policy_metadata(self) -> None:
        policy = GreedyPolicy()

        assert policy.name == "greedy"
        assert policy.version == "1.0"

    def test_scores_candidates_using_preference_dot_product(
        self,
        context: PolicyContext,
    ) -> None:
        policy = GreedyPolicy()

        scores = policy.score_candidates(context)

        score_by_id = {score.product_id: score.expected_reward for score in scores}

        assert score_by_id == {
            "A": pytest.approx(1.0),
            "B": pytest.approx(0.0),
            "C": pytest.approx(0.5),
        }

    def test_greedy_scores_have_zero_uncertainty(
        self,
        context: PolicyContext,
    ) -> None:
        policy = GreedyPolicy()

        scores = policy.score_candidates(context)

        assert all(score.uncertainty == 0.0 for score in scores)
        assert all(score.selection_probability is None for score in scores)

    def test_selects_highest_scoring_candidate(
        self,
        context: PolicyContext,
    ) -> None:
        policy = GreedyPolicy()

        decision = policy.select_action(context, position=0)

        assert decision.product_id == "A"
        assert decision.position == 0
        assert decision.expected_reward == pytest.approx(1.0)
        assert decision.uncertainty == 0.0
        assert decision.selection_probability == 1.0

    def test_breaks_ties_by_product_id(
        self,
        user_state: UserPreferenceState,
    ) -> None:
        context = PolicyContext(
            user_state=user_state,
            candidate_embeddings={
                "B": np.array([1.0, 0.0, 0.0]),
                "A": np.array([1.0, 0.0, 0.0]),
            },
        )

        decision = GreedyPolicy().select_action(context, position=0)

        assert decision.product_id == "A"

    def test_state_can_be_saved_and_restored(self) -> None:
        policy = GreedyPolicy()

        state = policy.state_dict()

        restored_policy = GreedyPolicy()
        restored_policy.load_state_dict(state)

        assert restored_policy.state_dict() == state

    def test_rejects_state_from_different_policy(self) -> None:
        policy = GreedyPolicy()

        with pytest.raises(ValueError, match="different policy"):
            policy.load_state_dict(
                {
                    "policy_name": "random",
                    "policy_version": "1.0",
                }
            )

    def test_rejects_unsupported_policy_version(self) -> None:
        policy = GreedyPolicy()

        with pytest.raises(ValueError, match="unsupported policy version"):
            policy.load_state_dict(
                {
                    "policy_name": "greedy",
                    "policy_version": "2.0",
                }
            )

    def test_rejects_non_finite_expected_reward(self) -> None:
        user_state = UserPreferenceState(
            user_id="user-1",
            preference=np.array([1e308, 1e308, 1e308]),
            interaction_count=3,
            updated_at=datetime.now(UTC),
        )

        context = PolicyContext(
            user_state=user_state,
            candidate_embeddings={
                "A": np.array([1e308, 1e308, 1e308]),
            },
        )

        policy = GreedyPolicy()

        with pytest.raises(ValueError, match="expected reward"):
            policy.score_candidates(context)
