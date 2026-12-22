"""Tests for the simulator check of off-policy estimators."""

import numpy as np
import pytest

from closet_canvas.evaluation.application.ope_validation import run_validation


@pytest.fixture(scope="module")
def embeddings() -> np.ndarray:
    matrix = np.random.default_rng(0).normal(size=(150, 12))
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def sharp_target_report(embeddings):
    return run_validation(
        embeddings,
        replications=12,
        contexts_per_replication=100,
        target_temperature=0.1,
        truth_samples=200,
        seed=0,
    )


def test_report_lists_each_estimator_with_finite_errors(sharp_target_report) -> None:
    names = [check.name for check in sharp_target_report.checks]

    assert names == ["ips", "snips", "dr"]
    for check in sharp_target_report.checks:
        assert np.isfinite(check.bias)
        assert check.rmse >= 0.0
        assert check.mean_effective_sample_size > 0.0


def test_snips_has_lower_error_than_ips_when_overlap_is_poor(
    sharp_target_report,
) -> None:
    by_name = {check.name: check for check in sharp_target_report.checks}

    # A sharp target rarely reproduces the logged slate, so IPS weights explode.
    assert by_name["snips"].rmse < by_name["ips"].rmse
    assert sharp_target_report.checks[0].mean_effective_sample_size < 10.0


def test_rejects_pool_larger_than_catalog(embeddings) -> None:
    with pytest.raises(ValueError, match="pool_size"):
        run_validation(embeddings[:10], pool_size=50, replications=2)
