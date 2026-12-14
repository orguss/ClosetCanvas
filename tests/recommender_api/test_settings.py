"""Recommender settings: defaults match the benchmark-validated serving configuration."""

from app.recommender_settings import RecommenderSettings


def test_serving_defaults_are_deterministic_argmax() -> None:
    settings = RecommenderSettings()

    assert settings.temperature == 0.0
    assert settings.exploration_rate == 0.0
    assert settings.preference_variant == "gradient"


def test_temperature_reads_from_prefixed_environment(monkeypatch) -> None:
    monkeypatch.setenv("CC_TEMPERATURE", "0.5")

    assert RecommenderSettings().temperature == 0.5
