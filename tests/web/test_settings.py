"""Recommender settings: defaults match the benchmark-validated serving configuration."""

import pytest
from pydantic import ValidationError

from closet_canvas.recommendation.application.settings import RecommenderSettings


def test_serving_defaults_sample_after_first_slate() -> None:
    settings = RecommenderSettings()

    # Later slates sample (temperature > 0); the first slate is argmax in code.
    assert (
        settings.temperature == 2.0
    )  # temperature sweep result (temperature-sweep/summary.json)
    assert settings.exploration_rate == 0.0
    assert settings.preference_variant == "gradient"


def test_arm_mode_defaults_to_learned_and_reads_ab(monkeypatch) -> None:
    monkeypatch.delenv("CC_ARM_MODE", raising=False)
    assert RecommenderSettings().arm_mode == "learned"

    monkeypatch.setenv("CC_ARM_MODE", "ab")
    assert RecommenderSettings().arm_mode == "ab"


def test_temperature_reads_from_prefixed_environment(monkeypatch) -> None:
    monkeypatch.setenv("CC_TEMPERATURE", "0.5")

    assert RecommenderSettings().temperature == 0.5


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("CC_POLICY", "btucbb"),
        ("CC_ARM_MODE", "a/b"),
        ("CC_DISPLAY_ORDER", "shuffled"),
        ("CC_PREFERENCE_VARIANT", "map"),
        ("CC_TEMPERATURE", "-1"),
    ],
)
def test_unknown_setting_values_fail_at_startup(monkeypatch, variable, value) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValidationError):
        RecommenderSettings()
