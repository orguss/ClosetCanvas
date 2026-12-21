"""Tests for the recommendation policy interface."""

from collections.abc import Mapping
from datetime import UTC, datetime

import numpy as np
import pytest
from numpy.typing import NDArray

from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.policies.base import (
    BasePolicy,
    PolicyContext,
    PolicyScore,
)
from closet_canvas.recommendation.domain.types import (
    PolicyDecision,
    UserPreferenceState,
)


@pytest.fixture
def user_state() -> UserPreferenceState:
    return UserPreferenceState(
        user_id="user-1",
        preference=np.array([1.0, 0.0, 0.0]),
        interaction_count=2,
        updated_at=datetime.now(UTC),
    )


@pytest.fixture
def candidate_embeddings() -> dict[str, NDArray[np.float64]]:
    return {
        "A": np.array([1.0, 0.0, 0.0]),
        "B": np.array([0.0, 1.0, 0.0]),
        "C": np.array([0.0, 0.0, 1.0]),
    }


@pytest.fixture
def policy_context(
    user_state: UserPreferenceState,
    candidate_embeddings: dict[str, NDArray[np.float64]],
) -> PolicyContext:
    return PolicyContext(
        user_state=user_state,
        candidate_embeddings=candidate_embeddings,
    )


class DummyPolicy(BasePolicy):
    """Minimal policy implementation for testing the interface."""

    def __init__(self) -> None:
        self.update_count = 0

    @property
    def name(self) -> str:
        return "dummy"

    @property
    def version(self) -> str:
        return "1.0"

    def score_candidates(
        self,
        context: PolicyContext,
    ) -> tuple[PolicyScore, ...]:
        preference = context.user_state.preference

        return tuple(
            PolicyScore(
                product_id=product_id,
                expected_reward=float(np.dot(preference, embedding)),
                uncertainty=0.0,
            )
            for product_id, embedding in context.candidate_embeddings.items()
        )

    def select_action(
        self,
        context: PolicyContext,
        position: int,
    ) -> PolicyDecision:
        scores = self.score_candidates(context)

        selected_score = max(
            scores,
            key=lambda score: score.expected_reward,
        )

        return self.create_decision(selected_score, position)

    def update(
        self,
        feedback: ProcessedFeedback,
        context: PolicyContext,
    ) -> None:
        del feedback, context
        self.update_count += 1

    def state_dict(self) -> dict[str, object]:
        return {"update_count": self.update_count}

    def load_state_dict(
        self,
        state: Mapping[str, object],
    ) -> None:
        update_count = state.get("update_count")

        if (
            isinstance(update_count, bool)
            or not isinstance(update_count, int)
            or update_count < 0
        ):
            raise ValueError("update_count must be a non-negative integer")

        self.update_count = update_count


def test_base_policy_is_abstract() -> None:
    with pytest.raises(TypeError):
        BasePolicy()


def test_policy_context_accepts_valid_inputs(
    policy_context: PolicyContext,
) -> None:
    assert policy_context.user_state.user_id == "user-1"
    assert tuple(policy_context.candidate_embeddings) == ("A", "B", "C")


def test_policy_context_rejects_non_mapping_candidates(
    user_state: UserPreferenceState,
) -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        PolicyContext(
            user_state=user_state,
            candidate_embeddings=[("A", np.array([1.0, 0.0, 0.0]))],
        )


def test_policy_context_rejects_empty_candidates(
    user_state: UserPreferenceState,
) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        PolicyContext(
            user_state=user_state,
            candidate_embeddings={},
        )


def test_policy_context_rejects_invalid_product_id(
    user_state: UserPreferenceState,
) -> None:
    with pytest.raises(ValueError, match="non-empty strings"):
        PolicyContext(
            user_state=user_state,
            candidate_embeddings={" ": np.array([1.0, 0.0, 0.0])},
        )


def test_policy_context_rejects_dimension_mismatch(
    user_state: UserPreferenceState,
) -> None:
    with pytest.raises(ValueError, match="dimension"):
        PolicyContext(
            user_state=user_state,
            candidate_embeddings={
                "A": np.array([1.0, 0.0]),
            },
        )


def test_policy_context_rejects_non_numeric_embeddings(
    user_state: UserPreferenceState,
) -> None:
    with pytest.raises(ValueError, match="real numeric"):
        PolicyContext(
            user_state=user_state,
            candidate_embeddings={
                "A": np.array(["one", "two", "three"]),
            },
        )


def test_policy_context_rejects_non_finite_embeddings(
    user_state: UserPreferenceState,
) -> None:
    with pytest.raises(ValueError, match="finite"):
        PolicyContext(
            user_state=user_state,
            candidate_embeddings={
                "A": np.array([1.0, np.nan, 0.0]),
            },
        )


def test_user_preference_state_rejects_non_finite_preference() -> None:
    with pytest.raises(ValueError, match="finite number"):
        UserPreferenceState(
            user_id="user-1",
            preference=np.array([1.0, np.inf, 0.0]),
            interaction_count=2,
            updated_at=datetime.now(UTC),
        )


def test_policy_context_prevents_candidate_mapping_changes(
    policy_context: PolicyContext,
) -> None:
    with pytest.raises(TypeError):
        policy_context.candidate_embeddings["D"] = np.array([0.0, 0.0, 1.0])


def test_policy_context_prevents_embedding_mutation(
    policy_context: PolicyContext,
) -> None:
    with pytest.raises(ValueError):
        policy_context.candidate_embeddings["A"][0] = 0.5


def test_policy_context_copies_candidate_embeddings(
    user_state: UserPreferenceState,
) -> None:
    original_embedding = np.array([1.0, 0.0, 0.0])

    context = PolicyContext(
        user_state=user_state,
        candidate_embeddings={"A": original_embedding},
    )

    original_embedding[0] = 0.0

    assert context.candidate_embeddings["A"][0] == 1.0


def test_policy_score_accepts_valid_values() -> None:
    score = PolicyScore(
        product_id="A",
        expected_reward=0.8,
        uncertainty=0.2,
        selection_probability=0.5,
    )

    assert score.product_id == "A"
    assert score.expected_reward == 0.8
    assert score.uncertainty == 0.2
    assert score.selection_probability == 0.5


@pytest.mark.parametrize(
    ("expected_reward", "uncertainty", "selection_probability"),
    [
        (float("nan"), 0.1, 0.5),
        (float("inf"), 0.1, 0.5),
        (0.5, float("inf"), 0.5),
        (0.5, -0.1, 0.5),
        (0.5, 0.1, -0.1),
        (0.5, 0.1, 1.1),
        (0.5, 0.1, float("nan")),
        (True, 0.1, 0.5),
        (0.5, True, 0.5),
        (0.5, 0.1, True),
        ("0.5", 0.1, 0.5),
    ],
)
def test_policy_score_rejects_invalid_values(
    expected_reward: float,
    uncertainty: float,
    selection_probability: float,
) -> None:
    with pytest.raises(ValueError):
        PolicyScore(
            product_id="A",
            expected_reward=expected_reward,
            uncertainty=uncertainty,
            selection_probability=selection_probability,
        )


def test_policy_score_rejects_empty_product_id() -> None:
    with pytest.raises(ValueError, match="product_id"):
        PolicyScore(
            product_id=" ",
            expected_reward=0.5,
            uncertainty=0.1,
        )


def test_policy_score_allows_missing_selection_probability() -> None:
    score = PolicyScore(
        product_id="A",
        expected_reward=0.5,
        uncertainty=0.1,
    )

    assert score.selection_probability is None


def test_dummy_policy_exposes_identity() -> None:
    policy = DummyPolicy()

    assert policy.name == "dummy"
    assert policy.version == "1.0"


def test_dummy_policy_scores_all_candidates(
    policy_context: PolicyContext,
) -> None:
    policy = DummyPolicy()

    scores = policy.score_candidates(policy_context)

    assert len(scores) == 3
    assert {score.product_id for score in scores} == {"A", "B", "C"}

    score_by_id = {score.product_id: score.expected_reward for score in scores}

    assert score_by_id["A"] == pytest.approx(1.0)
    assert score_by_id["B"] == pytest.approx(0.0)
    assert score_by_id["C"] == pytest.approx(0.0)


def test_dummy_policy_selects_action(
    policy_context: PolicyContext,
) -> None:
    policy = DummyPolicy()

    decision = policy.select_action(
        context=policy_context,
        position=0,
    )

    assert isinstance(decision, PolicyDecision)
    assert decision.product_id == "A"
    assert decision.position == 0
    assert decision.expected_reward == pytest.approx(1.0)


def test_create_decision_preserves_score_information() -> None:
    score = PolicyScore(
        product_id="B",
        expected_reward=0.7,
        uncertainty=0.3,
        selection_probability=0.4,
    )

    decision = BasePolicy.create_decision(
        score=score,
        position=2,
    )

    assert decision.product_id == "B"
    assert decision.position == 2
    assert decision.expected_reward == 0.7
    assert decision.uncertainty == 0.3
    assert decision.selection_probability == 0.4


def test_create_decision_rejects_invalid_score() -> None:
    with pytest.raises(TypeError, match="must be a PolicyScore"):
        BasePolicy.create_decision(
            score="invalid",
            position=0,
        )


def test_policy_state_can_be_saved_and_restored() -> None:
    policy = DummyPolicy()
    policy.update_count = 5

    saved_state = policy.state_dict()

    restored_policy = DummyPolicy()
    restored_policy.load_state_dict(saved_state)

    assert restored_policy.update_count == 5


@pytest.mark.parametrize(
    "invalid_state",
    [
        {},
        {"update_count": -1},
        {"update_count": 1.5},
        {"update_count": True},
        {"update_count": "5"},
    ],
)
def test_policy_rejects_invalid_restored_state(
    invalid_state: dict[str, object],
) -> None:
    policy = DummyPolicy()

    with pytest.raises(ValueError, match="update_count"):
        policy.load_state_dict(invalid_state)
