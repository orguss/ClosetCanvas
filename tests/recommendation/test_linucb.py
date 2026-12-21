"""Tests for the LinUCB contextual bandit policy."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from closet_canvas.recommendation.domain.config import PolicyConfig
from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.policies import (
    LinUCBPolicy,
    PolicyContext,
)
from closet_canvas.recommendation.domain.types import (
    RankingFeedback,
    UserPreferenceState,
)


@pytest.fixture
def context() -> PolicyContext:
    """Create a context with three candidate products."""
    user_state = UserPreferenceState(
        user_id="user-1",
        preference=(0.0, 0.0),
        interaction_count=0,
        updated_at=datetime.now(UTC),
    )

    embeddings = {
        "A": np.array([1.0, 0.0]),
        "B": np.array([0.0, 1.0]),
        "C": np.array([0.6, 0.8]),
    }

    return PolicyContext(
        user_state=user_state,
        candidate_embeddings=embeddings,
    )


def create_feedback(
    user_id: str = "user-1",
    rewards: tuple[tuple[str, float], ...] = (
        ("A", 1.0),
        ("B", 0.0),
    ),
) -> ProcessedFeedback:
    """Create processed feedback for policy tests."""
    product_ids = tuple(product_id for product_id, _ in rewards)

    feedback = RankingFeedback(
        recommendation_id="recommendation-1",
        user_id=user_id,
        ranked_product_ids=product_ids,
    )

    displayed_positions = tuple(
        (product_id, position) for position, product_id in enumerate(product_ids)
    )

    pairwise_preferences = tuple(
        (preferred, less_preferred)
        for index, preferred in enumerate(product_ids)
        for less_preferred in product_ids[index + 1 :]
    )

    return ProcessedFeedback(
        feedback=feedback,
        displayed_positions=displayed_positions,
        pairwise_preferences=pairwise_preferences,
        rewards=rewards,
    )


class TestLinUCBInitialization:
    """Tests for policy initialization."""

    def test_default_initialization(self) -> None:
        policy = LinUCBPolicy()

        assert policy.name == "linucb"
        assert policy.version == "2.0.0"
        assert policy.models == {}

    def test_custom_configuration(self) -> None:
        config = PolicyConfig(
            name="linucb",
            exploration_coefficient=2.0,
            regularization=0.5,
        )

        policy = LinUCBPolicy(config)

        assert policy.config == config

    def test_rejects_non_linucb_configuration(self) -> None:
        config = PolicyConfig(name="greedy")

        with pytest.raises(ValueError, match="name='linucb'"):
            LinUCBPolicy(config)


class TestLinUCBScoring:
    """Tests for expected reward and uncertainty calculations."""

    def test_initial_expected_rewards_are_zero(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        scores = policy.score_candidates(context)

        assert all(score.expected_reward == 0.0 for score in scores)

    def test_initial_uncertainty_is_positive(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        scores = policy.score_candidates(context)

        assert all(score.uncertainty > 0.0 for score in scores)

    def test_zero_exploration_coefficient_removes_bonus(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy(
            PolicyConfig(
                exploration_coefficient=0.0,
            )
        )

        scores = policy.score_candidates(context)

        assert all(score.uncertainty == 0.0 for score in scores)

    def test_scores_every_candidate(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        scores = policy.score_candidates(context)

        assert {score.product_id for score in scores} == {
            "A",
            "B",
            "C",
        }

    def test_uncertainty_decreases_after_observations(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        initial_scores = {
            score.product_id: score for score in policy.score_candidates(context)
        }

        policy.update(
            create_feedback(
                rewards=(("A", 1.0),),
            ),
            context,
        )

        updated_scores = {
            score.product_id: score for score in policy.score_candidates(context)
        }

        assert updated_scores["A"].uncertainty < initial_scores["A"].uncertainty

    def test_expected_reward_changes_after_feedback(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy(PolicyConfig(exploration_coefficient=0.0))

        initial_scores = {
            score.product_id: score for score in policy.score_candidates(context)
        }

        policy.update(
            create_feedback(
                rewards=(("A", 1.0),),
            ),
            context,
        )

        updated_scores = {
            score.product_id: score for score in policy.score_candidates(context)
        }

        assert updated_scores["A"].expected_reward > (
            initial_scores["A"].expected_reward
        )


class TestLinUCBSelection:
    """Tests for upper confidence bound selection."""

    def test_selects_highest_ucb(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        scores = policy.score_candidates(context)

        expected_id = min(
            scores,
            key=lambda score: (
                -(score.expected_reward + score.uncertainty),
                score.product_id,
            ),
        ).product_id

        decision = policy.select_action(
            context=context,
            position=0,
        )

        assert decision.product_id == expected_id

    def test_exploration_bonus_changes_selection(self) -> None:
        user_state = UserPreferenceState(
            user_id="user-1",
            preference=(0.0, 0.0),
            interaction_count=0,
            updated_at=datetime.now(UTC),
        )

        embeddings = {
            "A": np.array([1.0, 0.0]),
            "B": np.array([0.0, 1.0]),
        }

        context = PolicyContext(
            user_state=user_state,
            candidate_embeddings=embeddings,
        )

        policy = LinUCBPolicy(
            PolicyConfig(
                exploration_coefficient=2.0,
                regularization=1.0,
            )
        )

        policy.update(
            create_feedback(
                rewards=(("A", 0.0),),
            ),
            context,
        )

        decision = policy.select_action(context, position=0)

        assert decision.product_id == "B"

    def test_selection_probability_is_one(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        decision = policy.select_action(context, position=0)

        assert decision.selection_probability == 1.0

    def test_preserves_requested_position(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        decision = policy.select_action(context, position=3)

        assert decision.position == 3

    def test_rejects_negative_position(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        with pytest.raises(ValueError, match="non-negative"):
            policy.select_action(context, position=-1)

    def test_rejects_non_integer_position(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        with pytest.raises(TypeError, match="integer"):
            policy.select_action(context, position=1.5)


class TestLinUCBUpdates:
    """Tests for feedback-driven model updates."""

    def test_updates_user_model(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        policy.update(create_feedback(), context)

        diagonal, vector, update_count = policy.models["user-1"]

        assert diagonal.shape == (2,)
        assert vector.shape == (2,)
        assert update_count == 2

    def test_updates_only_observed_products(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        policy.update(
            create_feedback(
                rewards=(("A", 1.0),),
            ),
            context,
        )

        diagonal, vector, update_count = policy.models["user-1"]

        expected_diagonal = np.array([2.0, 1.0])
        expected_vector = np.array([1.0, 0.0])

        np.testing.assert_allclose(diagonal, expected_diagonal)
        np.testing.assert_allclose(vector, expected_vector)

        assert update_count == 1

    def test_rejects_feedback_for_another_user(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        feedback = create_feedback(
            user_id="another-user",
        )

        with pytest.raises(ValueError, match="user_id"):
            policy.update(feedback, context)

    def test_rejects_unknown_product(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        feedback = create_feedback(
            rewards=(("UNKNOWN", 1.0),),
        )

        with pytest.raises(ValueError, match="unknown product"):
            policy.update(feedback, context)

    def test_rejects_out_of_range_reward(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        feedback = create_feedback(
            rewards=(("A", 1.5),),
        )

        with pytest.raises(ValueError, match="between 0 and 1"):
            policy.update(feedback, context)

    def test_rejects_empty_rewards(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        feedback = create_feedback(rewards=())

        with pytest.raises(ValueError, match="at least one reward"):
            policy.update(feedback, context)

    def test_models_are_separate_between_users(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        policy.update(create_feedback(), context)

        second_user_state = UserPreferenceState(
            user_id="user-2",
            preference=(0.0, 0.0),
            interaction_count=0,
            updated_at=datetime.now(UTC),
        )

        second_context = PolicyContext(
            user_state=second_user_state,
            candidate_embeddings=context.candidate_embeddings,
        )

        second_user_scores = policy.score_candidates(second_context)

        assert all(score.expected_reward == 0.0 for score in second_user_scores)

        assert "user-1" in policy.models
        assert "user-2" in policy.models

    def test_rejects_changed_feature_dimension(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        policy.score_candidates(context)

        changed_state = UserPreferenceState(
            user_id="user-1",
            preference=(0.0, 0.0, 0.0),
            interaction_count=0,
            updated_at=datetime.now(UTC),
        )

        changed_context = PolicyContext(
            user_state=changed_state,
            candidate_embeddings={
                "A": np.array([1.0, 0.0, 0.0]),
                "B": np.array([0.0, 1.0, 0.0]),
            },
        )

        with pytest.raises(ValueError, match="feature dimension"):
            policy.score_candidates(changed_context)


class TestLinUCBState:
    """Tests for model serialization and restoration."""

    def test_state_dict_contains_policy_metadata(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        policy.score_candidates(context)

        state = policy.state_dict()

        assert state["schema_version"] == 2
        assert state["policy_name"] == "linucb"
        assert state["policy_version"] == "2.0.0"
        assert "user-1" in state["users"]

    def test_restores_model_state(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()

        policy.update(create_feedback(), context)

        original_scores = policy.score_candidates(context)

        restored_policy = LinUCBPolicy()
        restored_policy.load_state_dict(policy.state_dict())

        restored_scores = restored_policy.score_candidates(context)

        assert len(original_scores) == len(restored_scores)

        for original, restored in zip(
            original_scores,
            restored_scores,
            strict=True,
        ):
            assert original.product_id == restored.product_id
            assert original.expected_reward == pytest.approx(restored.expected_reward)
            assert original.uncertainty == pytest.approx(restored.uncertainty)

    def test_rejects_previous_state_schema(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()
        policy.score_candidates(context)

        state = policy.state_dict()
        state["schema_version"] = 1

        restored_policy = LinUCBPolicy()

        with pytest.raises(ValueError, match="schema version"):
            restored_policy.load_state_dict(state)

    def test_rejects_incompatible_configuration(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()
        policy.score_candidates(context)

        state = policy.state_dict()

        incompatible_policy = LinUCBPolicy(PolicyConfig(exploration_coefficient=2.0))

        with pytest.raises(ValueError, match="exploration coefficient"):
            incompatible_policy.load_state_dict(state)

    def test_rejects_invalid_diagonal_shape(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()
        policy.score_candidates(context)

        state = policy.state_dict()
        state["users"]["user-1"]["a_diagonal"] = [[1.0]]

        restored_policy = LinUCBPolicy()

        with pytest.raises(ValueError, match="invalid shape"):
            restored_policy.load_state_dict(state)

    def test_rejects_non_positive_diagonal_value(
        self,
        context: PolicyContext,
    ) -> None:
        policy = LinUCBPolicy()
        policy.score_candidates(context)

        state = policy.state_dict()
        state["users"]["user-1"]["a_diagonal"] = [1.0, 0.0]

        restored_policy = LinUCBPolicy()

        with pytest.raises(ValueError, match="positive definite"):
            restored_policy.load_state_dict(state)

    def test_rejects_non_mapping_state(self) -> None:
        policy = LinUCBPolicy()

        with pytest.raises(TypeError, match="mapping"):
            policy.load_state_dict([])
