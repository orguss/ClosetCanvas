"""Tests for preference estimator variants: gradient, SGD with decay, MAP refit."""

import numpy as np
import pytest

from closet_canvas.recommendation.domain.config import PreferenceConfig
from closet_canvas.recommendation.domain.feedback import FeedbackProcessor
from closet_canvas.recommendation.domain.preference import PreferenceEstimator
from closet_canvas.recommendation.domain.types import (
    Interaction,
    RankingFeedback,
    UserPreferenceState,
)

VECTORS = {
    "p1": np.array([1.0, 0.0, 0.0]),
    "p2": np.array([0.0, 1.0, 0.0]),
    "p3": np.array([0.0, 0.0, 1.0]),
    "p4": np.array([0.7, 0.7, 0.0]),
}


class _Catalog:
    def get_embedding(self, product_id: str) -> np.ndarray:
        return VECTORS[product_id].astype(np.float32)


def _processed(recommendation_id: str, ranked: tuple[str, ...]):
    interaction = Interaction(
        recommendation_id=recommendation_id,
        user_id="user-1",
        displayed_product_ids=tuple(sorted(ranked)),
        policy_name="linucb",
        policy_version="1.0",
    )
    feedback = RankingFeedback(
        recommendation_id=recommendation_id,
        user_id="user-1",
        ranked_product_ids=ranked,
    )
    return FeedbackProcessor().process(feedback=feedback, interaction=interaction)


def _state(preference, interaction_count=0) -> UserPreferenceState:
    return UserPreferenceState(
        user_id="user-1",
        preference=tuple(float(v) for v in preference),
        interaction_count=interaction_count,
    )


def _estimator(variant: str, **overrides) -> PreferenceEstimator:
    values = {"variant": variant, "learning_rate": 0.5, "optimization_steps": 50}
    values.update(overrides)
    return PreferenceEstimator(PreferenceConfig(**values))


def test_config_rejects_unknown_variant() -> None:
    with pytest.raises(ValueError, match="variant"):
        PreferenceConfig(variant="unknown")


def test_config_rejects_negative_decay() -> None:
    with pytest.raises(ValueError, match="decay"):
        PreferenceConfig(variant="sgd_decay", decay=-1.0)


def test_default_variant_is_gradient() -> None:
    assert PreferenceConfig().variant == "gradient"


def test_sgd_step_shrinks_as_interactions_accumulate() -> None:
    feedback = _processed("r1", ("p1", "p2", "p3"))
    estimator = _estimator("sgd_decay", decay=1.0)
    start = _state(np.zeros(3))

    early = estimator.update(start, feedback, _Catalog())
    late = estimator.update(
        _state(np.zeros(3), interaction_count=100), feedback, _Catalog()
    )

    assert np.linalg.norm(early.preference) > np.linalg.norm(late.preference)


def test_sgd_decay_reduces_logistic_loss_over_rounds() -> None:
    feedback = _processed("r1", ("p1", "p2", "p3", "p4"))
    estimator = _estimator("sgd_decay", decay=0.0, learning_rate=0.2)
    diffs = np.stack(
        [VECTORS[a] - VECTORS[b] for a, b in feedback.pairwise_preferences]
    )

    def loss(theta):
        return float(np.mean(np.logaddexp(0.0, -(diffs @ theta))))

    state = _state(np.zeros(3))
    first = loss(np.zeros(3))
    for count in range(20):
        state = estimator.update(
            _state(state.preference, interaction_count=count), feedback, _Catalog()
        )
    assert loss(np.asarray(state.preference)) < first


def test_map_refit_uses_history_pairs() -> None:
    current = _processed("r2", ("p3", "p2", "p1"))
    history = [_processed("r1", ("p1", "p2", "p3"))]
    estimator = _estimator("map_refit")

    without_history = estimator.update(_state(np.zeros(3)), current, _Catalog())
    with_history = estimator.update(
        _state(np.zeros(3)), current, _Catalog(), history=history
    )

    assert not np.allclose(with_history.preference, without_history.preference)


def test_map_refit_ignores_incoming_state_and_is_deterministic() -> None:
    current = _processed("r2", ("p3", "p2", "p1"))
    history = [_processed("r1", ("p1", "p2", "p3"))]
    estimator = _estimator("map_refit")

    first = estimator.update(_state(np.ones(3)), current, _Catalog(), history=history)
    second = estimator.update(_state(np.zeros(3)), current, _Catalog(), history=history)

    np.testing.assert_allclose(first.preference, second.preference)


def test_history_is_rejected_for_gradient_variant() -> None:
    current = _processed("r2", ("p3", "p2", "p1"))

    with pytest.raises(ValueError, match="history"):
        _estimator("gradient").update(
            _state(np.zeros(3)),
            current,
            _Catalog(),
            history=[_processed("r1", ("p1", "p2", "p3"))],
        )
