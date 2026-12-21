"""Tests for off-policy slate estimators and sequential-softmax propensities."""

import itertools

import numpy as np
import pytest

from closet_canvas.evaluation.domain.offpolicy import (
    OffPolicyLog,
    doubly_robust_value,
    effective_sample_size,
    inverse_propensity_value,
    self_normalized_value,
    sequential_softmax_log_probability,
)


def _log(rewards, logging, target) -> OffPolicyLog:
    return OffPolicyLog(
        rewards=np.asarray(rewards, dtype=float),
        logging_propensities=np.asarray(logging, dtype=float),
        target_propensities=np.asarray(target, dtype=float),
    )


def test_ips_equals_plain_mean_when_target_matches_logging() -> None:
    log = _log([0.2, 0.8, 0.5], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3])

    assert inverse_propensity_value(log) == pytest.approx(np.mean([0.2, 0.8, 0.5]))


def test_snips_is_weight_normalized_mean() -> None:
    log = _log([1.0, 0.0], [0.5, 0.5], [0.75, 0.25])

    # Weights 1.5 and 0.5: (1.5 * 1 + 0.5 * 0) / 2.
    assert self_normalized_value(log) == pytest.approx(0.75)


def test_snips_rejects_zero_target_mass() -> None:
    log = _log([0.4], [0.5], [0.0])

    with pytest.raises(ValueError, match="no mass"):
        self_normalized_value(log)


def test_effective_sample_size_is_n_for_uniform_weights() -> None:
    log = _log([0.1, 0.2, 0.3, 0.4], [0.2] * 4, [0.2] * 4)

    assert effective_sample_size(log) == pytest.approx(4.0)


def test_effective_sample_size_drops_for_skewed_weights() -> None:
    log = _log([0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.5, 0.01], [0.5, 0.5, 0.5, 0.5])

    assert effective_sample_size(log) < 2.0


def test_doubly_robust_is_exact_for_perfect_model() -> None:
    log = _log([0.3, 0.9], [0.5, 0.25], [0.4, 0.75])
    model_logged = np.array([0.3, 0.9])

    value = doubly_robust_value(
        log,
        model_logged=model_logged,
        model_target_expectation=np.array([0.6, 0.7]),
    )

    assert value == pytest.approx(np.mean([0.6, 0.7]))


def test_doubly_robust_rejects_mismatched_model_length() -> None:
    log = _log([0.3, 0.9], [0.5, 0.25], [0.4, 0.75])

    with pytest.raises(ValueError, match="number of logged slates"):
        doubly_robust_value(
            log,
            model_logged=np.array([0.3]),
            model_target_expectation=np.array([0.6, 0.7]),
        )


@pytest.mark.parametrize(
    "logging, message",
    [([0.0, 0.5], "logging propensities"), ([1.2, 0.5], "logging propensities")],
)
def test_log_rejects_invalid_logging_propensities(logging, message) -> None:
    with pytest.raises(ValueError, match=message):
        _log([0.1, 0.2], logging, [0.5, 0.5])


def test_log_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        _log([0.1, 0.2], [0.5], [0.5, 0.5])


def test_sequential_softmax_matches_hand_computed_probability() -> None:
    scores = np.array([0.0, 1.0, 2.0])

    log_p = sequential_softmax_log_probability(scores, [2, 1], temperature=1.0)

    expected = (np.exp(2) / (1 + np.e + np.e**2)) * (np.e / (1 + np.e))
    assert np.exp(log_p) == pytest.approx(expected)


def test_slate_probabilities_sum_to_one_over_all_ordered_slates() -> None:
    scores = np.array([0.3, -0.2, 1.1])

    total = sum(
        np.exp(sequential_softmax_log_probability(scores, order, temperature=0.7))
        for order in itertools.permutations(range(3), 2)
    )

    assert total == pytest.approx(1.0)


def test_sequential_softmax_rejects_repeated_index() -> None:
    with pytest.raises(ValueError, match="distinct"):
        sequential_softmax_log_probability([0.0, 1.0], [1, 1], temperature=1.0)
