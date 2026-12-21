"""Tests for the diagonal BT-UCB dueling-bandit policy."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest

from closet_canvas.recommendation.domain.config import PolicyConfig
from closet_canvas.recommendation.domain.feedback import ProcessedFeedback
from closet_canvas.recommendation.domain.policies import BTUCBPolicy, PolicyContext
from closet_canvas.recommendation.domain.types import (
    RankingFeedback,
    UserPreferenceState,
)


def _context(preference=(0.0, 0.0)) -> PolicyContext:
    state = UserPreferenceState(
        user_id="user-1",
        preference=np.asarray(preference, dtype=np.float64),
        interaction_count=0,
        updated_at=datetime.now(UTC),
    )
    return PolicyContext(
        user_state=state,
        candidate_embeddings={
            "A": np.array([1.0, 0.0]),
            "B": np.array([0.0, 1.0]),
            "C": np.array([0.6, 0.8]),
        },
    )


def _pairwise(ranked: tuple[str, ...]) -> ProcessedFeedback:
    feedback = RankingFeedback(
        recommendation_id="rec-1",
        user_id="user-1",
        ranked_product_ids=ranked,
    )
    pairs = tuple(
        (preferred, less)
        for index, preferred in enumerate(ranked)
        for less in ranked[index + 1 :]
    )
    return ProcessedFeedback(
        feedback=feedback,
        displayed_positions=tuple((pid, pos) for pos, pid in enumerate(ranked)),
        pairwise_preferences=pairs,
        rewards=tuple(
            (pid, 1.0 - pos / (len(ranked) - 1)) for pos, pid in enumerate(ranked)
        ),
    )


def _policy(alpha: float = 1.0) -> BTUCBPolicy:
    return BTUCBPolicy(
        PolicyConfig(name="btucb", exploration_coefficient=alpha, regularization=1.0)
    )


def test_config_accepts_btucb() -> None:
    assert PolicyConfig(name="btucb").name == "btucb"


def test_score_is_mean_plus_diagonal_bonus() -> None:
    policy = _policy(alpha=2.0)
    context = _context(preference=(1.0, 0.0))

    scores = {score.product_id: score for score in policy.score_candidates(context)}

    # Fresh diagonal A = lambda * I, so the bonus is alpha * ||x|| / sqrt(lambda).
    assert scores["A"].expected_reward == pytest.approx(1.0)
    assert scores["A"].uncertainty == pytest.approx(2.0)
    assert scores["B"].expected_reward == pytest.approx(0.0)
    assert scores["C"].expected_reward == pytest.approx(0.6)


def test_pair_update_reduces_uncertainty_along_the_comparison() -> None:
    policy = _policy(alpha=1.0)
    before = {s.product_id: s.uncertainty for s in policy.score_candidates(_context())}

    policy.update(_pairwise(("A", "B")), _context())
    after = {s.product_id: s.uncertainty for s in policy.score_candidates(_context())}

    # Zero preference gives p = 0.5, so A-B = (1, -1) adds 0.25 to each diagonal entry.
    assert after["A"] < before["A"]
    assert after["B"] < before["B"]
    assert after["A"] == pytest.approx(1.0 / np.sqrt(1.25))


def test_select_action_is_greedy_on_mean_when_bonus_is_zero() -> None:
    from closet_canvas.recommendation.domain.types import PolicyDecision

    policy = _policy(alpha=0.0)
    decision = policy.select_action(_context(preference=(1.0, 0.0)), position=0)

    assert isinstance(decision, PolicyDecision)
    assert decision.product_id == "A"
    assert decision.selection_probability == 1.0


def test_update_rejects_pairs_outside_the_candidates() -> None:
    policy = _policy()

    with pytest.raises(ValueError, match="unknown product"):
        policy.update(_pairwise(("A", "Z")), _context())


def test_state_round_trips_through_state_dict() -> None:
    policy = _policy()
    policy.update(_pairwise(("A", "B")), _context())
    restored = _policy()

    restored.load_state_dict(policy.state_dict())

    original = {
        s.product_id: s.uncertainty for s in policy.score_candidates(_context())
    }
    copy = {s.product_id: s.uncertainty for s in restored.score_candidates(_context())}
    assert copy == pytest.approx(original)
