"""Tests for recommender configuration models."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from closet_canvas.catalog.adapters.config import CatalogConfig
from closet_canvas.recommendation.adapters.storage import StorageConfig
from closet_canvas.recommendation.domain.config import (
    FeedbackConfig,
    PolicyConfig,
    PreferenceConfig,
    SlateConfig,
)


def test_default_configuration_values() -> None:
    """Default values should represent the initial recommender setup."""
    assert PreferenceConfig().learning_rate == 0.1
    assert PreferenceConfig().optimization_steps == 100
    assert FeedbackConfig().minimum_ranked_items == 2
    assert PolicyConfig().name == "linucb"
    assert SlateConfig().size == 5
    assert SlateConfig().candidate_pool_size == 100


def test_catalog_config_normalizes_paths() -> None:
    """Catalog paths should be normalized to Path objects."""
    config = CatalogConfig(
        metadata_path="data/processed/products.parquet",
        embeddings_path=Path("embeddings/combined_embeddings.npy"),
        product_ids_path="embeddings/product_ids.json",
    )

    assert config.metadata_path == Path("data/processed/products.parquet")
    assert config.embeddings_path == Path("embeddings/combined_embeddings.npy")
    assert config.product_ids_path == Path("embeddings/product_ids.json")


def test_catalog_config_allows_missing_paths() -> None:
    """Catalog paths should remain optional during development."""
    config = CatalogConfig()

    assert config.metadata_path is None
    assert config.embeddings_path is None
    assert config.product_ids_path is None


def test_catalog_config_rejects_empty_path() -> None:
    """Configured paths must not be empty strings."""
    with pytest.raises(ValueError, match="metadata_path"):
        CatalogConfig(metadata_path="   ")


def test_catalog_config_rejects_invalid_embedding_dimension() -> None:
    """Embedding dimensions must be positive integers."""
    with pytest.raises(ValueError, match="embedding_dimension"):
        CatalogConfig(embedding_dimension=0)

    with pytest.raises(ValueError, match="embedding_dimension"):
        CatalogConfig(embedding_dimension=-1)


def test_catalog_config_rejects_boolean_embedding_dimension() -> None:
    """Boolean values must not be accepted as integer dimensions."""
    with pytest.raises(ValueError, match="embedding_dimension"):
        CatalogConfig(embedding_dimension=True)


def test_preference_config_accepts_valid_parameters() -> None:
    """Preference configuration should accept valid custom parameters."""
    config = PreferenceConfig(
        learning_rate=0.05,
        optimization_steps=200,
        regularization=0.1,
        initialization="weighted_average",
    )

    assert config.learning_rate == 0.05
    assert config.optimization_steps == 200
    assert config.regularization == 0.1
    assert config.initialization == "weighted_average"


@pytest.mark.parametrize(
    "learning_rate",
    [0, -0.1, float("inf"), float("nan")],
)
def test_preference_config_rejects_invalid_learning_rate(
    learning_rate: float,
) -> None:
    """Preference learning rate must be finite and positive."""
    with pytest.raises(ValueError, match="learning_rate"):
        PreferenceConfig(learning_rate=learning_rate)


def test_preference_config_rejects_negative_regularization() -> None:
    """Preference regularization must not be negative."""
    with pytest.raises(ValueError, match="regularization"):
        PreferenceConfig(regularization=-0.1)


def test_preference_config_rejects_invalid_optimization_steps() -> None:
    """Preference optimization steps must be positive integers."""
    with pytest.raises(ValueError, match="optimization_steps"):
        PreferenceConfig(optimization_steps=0)

    with pytest.raises(ValueError, match="optimization_steps"):
        PreferenceConfig(optimization_steps=1.5)


def test_preference_config_rejects_unknown_initialization() -> None:
    """Preference initialization must use a supported strategy."""
    with pytest.raises(ValueError, match="initialization"):
        PreferenceConfig(initialization="random")

    with pytest.raises(ValueError, match="initialization"):
        PreferenceConfig(initialization=1)


def test_feedback_config_requires_pairwise_comparisons() -> None:
    """At least two ranked products are required for pairwise feedback."""
    with pytest.raises(ValueError, match="at least 2"):
        FeedbackConfig(minimum_ranked_items=1)


def test_feedback_config_rejects_invalid_partial_ranking_setting() -> None:
    """Partial ranking configuration must be boolean."""
    with pytest.raises(ValueError, match="allow_partial_rankings"):
        FeedbackConfig(allow_partial_rankings="yes")


def test_policy_config_accepts_supported_policies() -> None:
    """The planned baseline and contextual policies should be accepted."""
    for policy_name in ("linucb", "greedy", "random"):
        config = PolicyConfig(name=policy_name)
        assert config.name == policy_name


def test_policy_config_rejects_unknown_policy() -> None:
    """Policy names must be supported by the recommender."""
    with pytest.raises(ValueError, match="name"):
        PolicyConfig(name="unsupported")

    with pytest.raises(ValueError, match="name"):
        PolicyConfig(name=1)


def test_policy_config_rejects_negative_exploration_coefficient() -> None:
    """The exploration coefficient must not be negative."""
    with pytest.raises(ValueError, match="exploration_coefficient"):
        PolicyConfig(exploration_coefficient=-1.0)


def test_policy_config_requires_positive_regularization() -> None:
    """LinUCB regularization must be greater than zero."""
    with pytest.raises(ValueError, match="regularization"):
        PolicyConfig(regularization=0.0)


def test_slate_config_accepts_valid_parameters() -> None:
    """Slate configuration should accept valid custom parameters."""
    config = SlateConfig(
        size=10,
        candidate_pool_size=200,
        diversity_weight=0.25,
        allow_duplicates=False,
    )

    assert config.size == 10
    assert config.candidate_pool_size == 200
    assert config.diversity_weight == 0.25
    assert config.allow_duplicates is False


def test_slate_config_requires_candidate_pool_at_least_slate_size() -> None:
    """The candidate pool must be large enough to construct a slate."""
    with pytest.raises(ValueError, match="candidate_pool_size"):
        SlateConfig(size=10, candidate_pool_size=5)


@pytest.mark.parametrize(
    "diversity_weight",
    [-0.1, 1.1, float("nan")],
)
def test_slate_config_rejects_invalid_diversity_weight(
    diversity_weight: float,
) -> None:
    """Diversity weight must be finite and between zero and one."""
    with pytest.raises(ValueError, match="diversity_weight"):
        SlateConfig(diversity_weight=diversity_weight)


@pytest.mark.parametrize("exploration_rate", [-0.1, 1.1, float("nan")])
def test_slate_config_rejects_invalid_exploration_rate(
    exploration_rate: float,
) -> None:
    """Exploration rate must be finite and between zero and one."""
    with pytest.raises(ValueError, match="exploration_rate"):
        SlateConfig(exploration_rate=exploration_rate)


def test_storage_config_normalizes_directory() -> None:
    """Storage directory should be normalized to a Path."""
    config = StorageConfig(directory="data/recommender")

    assert config.directory == Path("data/recommender")


def test_configuration_models_are_immutable() -> None:
    """Configuration fields should not be mutable after initialization."""
    config = SlateConfig()

    with pytest.raises(FrozenInstanceError):
        config.size = 10
