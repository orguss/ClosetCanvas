"""Tests for the onboarding prior anchor (prior_strength, C9)."""

from __future__ import annotations

import numpy as np
import pytest

from closet_canvas.recommendation.domain.config import PreferenceConfig
from closet_canvas.recommendation.domain.preference import PreferenceEstimator
from closet_canvas.recommendation.domain.types import UserPreferenceState
from tests.recommendation.test_preference import MockCatalog, make_feedback


@pytest.fixture
def catalog() -> MockCatalog:
    return MockCatalog(
        {
            "A": np.array([1.0, 0.0], dtype=np.float32),
            "B": np.array([0.0, 1.0], dtype=np.float32),
            "C": np.array([-1.0, 0.0], dtype=np.float32),
        }
    )


def _state_with_prior(
    prior: tuple[float, ...] | None,
    start: tuple[float, ...] = (0.5, 0.5),
) -> UserPreferenceState:
    return UserPreferenceState(
        user_id="user-1",
        preference=start,
        interaction_count=1,
        prior=prior,
    )


def test_default_strength_ignores_prior(catalog: MockCatalog) -> None:
    feedback = make_feedback(("A", "B", "C"))
    base = PreferenceEstimator(PreferenceConfig())
    anchored_state = _state_with_prior((0.9, -0.9), start=(0.5, 0.5))

    without = base.update(_state_with_prior(None), feedback, catalog)
    with_prior = base.update(anchored_state, feedback, catalog)
    # Same start and same ranking; only the presence of a prior differs.

    assert without.preference == with_prior.preference


def test_positive_strength_pulls_toward_prior(catalog: MockCatalog) -> None:
    feedback = make_feedback(("B", "A", "C"))
    prior = (0.0, 1.0)
    weak = PreferenceEstimator(PreferenceConfig(prior_strength=0.0))
    strong = PreferenceEstimator(PreferenceConfig(prior_strength=5.0))

    state = _state_with_prior(prior)
    for _ in range(3):
        state = strong.update(state, feedback, catalog)
    anchored = np.asarray(state.preference)

    plain_state = _state_with_prior(prior)
    for _ in range(3):
        plain_state = weak.update(plain_state, feedback, catalog)
    plain = np.asarray(plain_state.preference)

    # The anchored estimate stays closer to the prior than the unanchored one.
    assert np.linalg.norm(anchored - np.asarray(prior)) < np.linalg.norm(
        plain - np.asarray(prior)
    )


def test_update_carries_prior_forward(catalog: MockCatalog) -> None:
    estimator = PreferenceEstimator(PreferenceConfig(prior_strength=1.0))
    updated = estimator.update(
        _state_with_prior((0.0, 1.0)),
        make_feedback(("A", "B")),
        catalog,
    )

    assert updated.prior == (0.0, 1.0)


def test_prior_strength_rejects_non_gradient_variants() -> None:
    with pytest.raises(ValueError, match="gradient variant"):
        PreferenceConfig(variant="sgd_decay", prior_strength=1.0)


def test_prior_strength_rejects_negative() -> None:
    with pytest.raises(ValueError):
        PreferenceConfig(prior_strength=-0.1)


def test_state_rejects_empty_prior() -> None:
    with pytest.raises(ValueError, match="prior"):
        UserPreferenceState(user_id="user-1", prior=())


def test_prior_round_trips_through_storage(tmp_path) -> None:
    from closet_canvas.recommendation.adapters.storage import (
        RecommenderStorage,
        StorageConfig,
    )

    storage = RecommenderStorage(StorageConfig(directory=tmp_path))
    state = _state_with_prior((0.0, 1.0))
    storage.save_preference_state(state)

    loaded = storage.load_preference_state("user-1")

    assert loaded is not None
    assert loaded.prior == (0.0, 1.0)


def test_version_one_record_loads_without_prior(tmp_path) -> None:
    import json

    from closet_canvas.recommendation.adapters.storage import (
        RecommenderStorage,
        StorageConfig,
    )

    storage = RecommenderStorage(StorageConfig(directory=tmp_path))
    storage.save_preference_state(_state_with_prior(None))
    record_files = [p for p in tmp_path.rglob("*.json") if "preference" in str(p)]
    assert record_files, "preference record not written"

    path = record_files[0]
    record = json.loads(path.read_text(encoding="utf-8"))
    record["schema_version"] = 1
    record["data"].pop("prior", None)
    path.write_text(json.dumps(record), encoding="utf-8")

    loaded = storage.load_preference_state("user-1")

    assert loaded is not None
    assert loaded.prior is None


def test_step_cap_limits_change_after_onboarding(catalog: MockCatalog) -> None:
    feedback = make_feedback(("A", "B", "C"))
    capped = PreferenceEstimator(PreferenceConfig(max_step=0.05))
    start = (0.0, 0.0)
    state = UserPreferenceState(user_id="user-1", preference=start, interaction_count=1)

    updated = capped.update(state, feedback, catalog)
    step = np.asarray(updated.preference) - np.asarray(start)

    assert np.linalg.norm(step) == pytest.approx(0.05, rel=1e-5)


def test_step_cap_does_not_touch_onboarding(catalog: MockCatalog) -> None:
    feedback = make_feedback(("A", "B", "C"))
    free = PreferenceEstimator(PreferenceConfig())
    capped = PreferenceEstimator(PreferenceConfig(max_step=0.05))
    state = UserPreferenceState(user_id="user-1", interaction_count=0)

    assert (
        free.update(state, feedback, catalog).preference
        == capped.update(state, feedback, catalog).preference
    )


def test_step_cap_zero_is_off(catalog: MockCatalog) -> None:
    feedback = make_feedback(("A", "B", "C"))
    state = UserPreferenceState(
        user_id="user-1", preference=(0.0, 0.0), interaction_count=1
    )

    free = PreferenceEstimator(PreferenceConfig()).update(state, feedback, catalog)
    default = PreferenceEstimator(PreferenceConfig(max_step=0.0)).update(
        state, feedback, catalog
    )

    assert free.preference == default.preference
    assert np.linalg.norm(np.asarray(free.preference)) > 0.05


def test_step_cap_rejects_negative() -> None:
    with pytest.raises(ValueError):
        PreferenceConfig(max_step=-1.0)
