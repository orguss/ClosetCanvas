"""Tests for paired bootstrap intervals and Holm adjustment."""

import numpy as np
import pytest

from closet_canvas.evaluation.domain.statistics import (
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
)


def test_bootstrap_ci_brackets_mean_and_is_seeded() -> None:
    differences = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    first = paired_bootstrap_ci(
        differences, rng=np.random.default_rng(0), n_resamples=2000
    )
    second = paired_bootstrap_ci(
        differences, rng=np.random.default_rng(0), n_resamples=2000
    )

    assert first == second
    mean, low, high = first
    assert mean == pytest.approx(3.0)
    assert low < mean < high


def test_bootstrap_ci_collapses_for_constant_differences() -> None:
    mean, low, high = paired_bootstrap_ci(
        np.full(10, 0.5), rng=np.random.default_rng(1), n_resamples=200
    )

    assert (mean, low, high) == pytest.approx((0.5, 0.5, 0.5))


def test_bootstrap_pvalue_is_small_for_consistent_shift() -> None:
    differences = np.full(50, 1.0) + np.random.default_rng(2).normal(0, 0.1, 50)

    p_value = paired_bootstrap_pvalue(
        differences, rng=np.random.default_rng(3), n_resamples=2000
    )

    assert p_value < 0.01


def test_bootstrap_pvalue_is_large_for_centered_differences() -> None:
    differences = np.array([-1.0, 1.0] * 25)

    p_value = paired_bootstrap_pvalue(
        differences, rng=np.random.default_rng(4), n_resamples=2000
    )

    assert p_value > 0.5


def test_holm_matches_hand_computed_example() -> None:
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.005])

    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])


def test_holm_is_capped_at_one() -> None:
    adjusted = holm_adjust([0.9, 0.8])

    assert adjusted.max() == pytest.approx(1.0)


def test_holm_rejects_out_of_range_pvalues() -> None:
    with pytest.raises(ValueError, match="p-values"):
        holm_adjust([1.2])


def test_bootstrap_rejects_fewer_than_two_units() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        paired_bootstrap_ci([-5.0], rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="at least 2"):
        paired_bootstrap_pvalue([0.01], rng=np.random.default_rng(0))
