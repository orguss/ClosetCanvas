"""Configuration models for the Closet Canvas recommender."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any


def validate_positive_integer(value: Any, field_name: str) -> int:
    """Validate that a value is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")

    return value


def validate_nonnegative_integer(value: Any, field_name: str) -> int:
    """Validate that a value is a non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")

    return value


def validate_finite_number(
    value: Any,
    field_name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """Validate a finite real number and optional inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a real number.")

    validated_value = float(value)

    if not isfinite(validated_value):
        raise ValueError(f"{field_name} must be finite.")

    if minimum is not None and validated_value < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}.")

    if maximum is not None and validated_value > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}.")

    return validated_value


def validate_boolean(value: Any, field_name: str) -> bool:
    """Validate that a value is a boolean."""
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean.")

    return value


def validate_path(value: str | Path, field_name: str) -> Path:
    """Normalize a non-empty string or path-like value to a Path."""
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{field_name} must not be empty.")

    try:
        validated_path = Path(value)
    except TypeError as error:
        raise ValueError(f"{field_name} must be a valid path.") from error

    return validated_path


@dataclass(frozen=True, slots=True)
class CatalogConfig:
    """Configure catalog metadata and embedding locations."""

    metadata_path: Path | None = None
    embeddings_path: Path | None = None
    product_ids_path: Path | None = None
    embedding_dimension: int | None = None
    normalize_embeddings: bool = True

    def __post_init__(self) -> None:
        """Validate catalog paths and embedding settings."""
        path_fields = (
            "metadata_path",
            "embeddings_path",
            "product_ids_path",
        )

        for field_name in path_fields:
            value = getattr(self, field_name)

            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    validate_path(value, field_name),
                )

        if self.embedding_dimension is not None:
            object.__setattr__(
                self,
                "embedding_dimension",
                validate_positive_integer(
                    self.embedding_dimension,
                    "embedding_dimension",
                ),
            )

        object.__setattr__(
            self,
            "normalize_embeddings",
            validate_boolean(
                self.normalize_embeddings,
                "normalize_embeddings",
            ),
        )


@dataclass(frozen=True, slots=True)
class PreferenceConfig:
    """Configure user preference estimation."""

    learning_rate: float = 0.1
    optimization_steps: int = 100
    regularization: float = 0.01
    initialization: str = "zero"

    def __post_init__(self) -> None:
        """Validate preference estimation parameters."""
        object.__setattr__(
            self,
            "learning_rate",
            validate_finite_number(
                self.learning_rate,
                "learning_rate",
                minimum=0.0,
            ),
        )

        if self.learning_rate == 0.0:
            raise ValueError("learning_rate must be greater than zero.")

        object.__setattr__(
            self,
            "optimization_steps",
            validate_positive_integer(
                self.optimization_steps,
                "optimization_steps",
            ),
        )

        object.__setattr__(
            self,
            "regularization",
            validate_finite_number(
                self.regularization,
                "regularization",
                minimum=0.0,
            ),
        )

        valid_initializations = {"zero", "weighted_average"}

        if (
            not isinstance(self.initialization, str)
            or self.initialization not in valid_initializations
        ):
            raise ValueError(
                f"initialization must be one of {sorted(valid_initializations)}."
            )


@dataclass(frozen=True, slots=True)
class FeedbackConfig:
    """Configure accepted ranking feedback."""

    minimum_ranked_items: int = 2
    allow_partial_rankings: bool = True

    def __post_init__(self) -> None:
        """Validate ranking feedback rules."""
        object.__setattr__(
            self,
            "minimum_ranked_items",
            validate_positive_integer(
                self.minimum_ranked_items,
                "minimum_ranked_items",
            ),
        )

        if self.minimum_ranked_items < 2:
            raise ValueError(
                "minimum_ranked_items must be at least 2 "
                "to generate pairwise comparisons."
            )

        object.__setattr__(
            self,
            "allow_partial_rankings",
            validate_boolean(
                self.allow_partial_rankings,
                "allow_partial_rankings",
            ),
        )


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    """Configure the recommendation policy."""

    name: str = "linucb"
    exploration_coefficient: float = 1.0
    regularization: float = 1.0

    def __post_init__(self) -> None:
        """Validate policy selection and exploration parameters."""
        valid_policies = {"linucb", "greedy", "random"}

        if not isinstance(self.name, str) or self.name not in valid_policies:
            raise ValueError(f"name must be one of {sorted(valid_policies)}.")

        object.__setattr__(
            self,
            "exploration_coefficient",
            validate_finite_number(
                self.exploration_coefficient,
                "exploration_coefficient",
                minimum=0.0,
            ),
        )

        object.__setattr__(
            self,
            "regularization",
            validate_finite_number(
                self.regularization,
                "regularization",
                minimum=0.0,
            ),
        )

        if self.regularization == 0.0:
            raise ValueError("regularization must be greater than zero.")


@dataclass(frozen=True, slots=True)
class SlateConfig:
    """Configure recommendation slate construction."""

    size: int = 5
    candidate_pool_size: int = 100
    diversity_weight: float = 0.15
    allow_duplicates: bool = False

    def __post_init__(self) -> None:
        """Validate slate size, candidate pool and diversity settings."""
        object.__setattr__(
            self,
            "size",
            validate_positive_integer(self.size, "size"),
        )

        object.__setattr__(
            self,
            "candidate_pool_size",
            validate_positive_integer(
                self.candidate_pool_size,
                "candidate_pool_size",
            ),
        )

        if self.candidate_pool_size < self.size:
            raise ValueError(
                "candidate_pool_size must be greater than or equal to size."
            )

        object.__setattr__(
            self,
            "diversity_weight",
            validate_finite_number(
                self.diversity_weight,
                "diversity_weight",
                minimum=0.0,
                maximum=1.0,
            ),
        )

        object.__setattr__(
            self,
            "allow_duplicates",
            validate_boolean(
                self.allow_duplicates,
                "allow_duplicates",
            ),
        )


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    """Configure recommendation evaluation."""

    cutoffs: tuple[int, ...] = (5, 10)
    random_seed: int = 42

    def __post_init__(self) -> None:
        """Validate evaluation cutoffs and random seed."""
        try:
            validated_cutoffs = tuple(self.cutoffs)
        except TypeError as error:
            raise ValueError("cutoffs must be an iterable of integers.") from error

        if not validated_cutoffs:
            raise ValueError("cutoffs must contain at least one value.")

        validated_cutoffs = tuple(
            validate_positive_integer(cutoff, "cutoff") for cutoff in validated_cutoffs
        )

        if len(set(validated_cutoffs)) != len(validated_cutoffs):
            raise ValueError("cutoffs must not contain duplicate values.")

        object.__setattr__(self, "cutoffs", validated_cutoffs)

        object.__setattr__(
            self,
            "random_seed",
            validate_nonnegative_integer(
                self.random_seed,
                "random_seed",
            ),
        )


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Configure persistent recommender storage."""

    directory: Path = Path("data/rl_recommender")

    def __post_init__(self) -> None:
        """Normalize and validate the storage directory."""
        object.__setattr__(
            self,
            "directory",
            validate_path(self.directory, "directory"),
        )


@dataclass(frozen=True, slots=True)
class RecommenderConfig:
    """Combine all configuration sections for the recommender."""

    catalog: CatalogConfig = CatalogConfig()
    preference: PreferenceConfig = PreferenceConfig()
    feedback: FeedbackConfig = FeedbackConfig()
    policy: PolicyConfig = PolicyConfig()
    slate: SlateConfig = SlateConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    storage: StorageConfig = StorageConfig()

    def __post_init__(self) -> None:
        """Ensure every configuration section has the expected type."""
        expected_types = {
            "catalog": CatalogConfig,
            "preference": PreferenceConfig,
            "feedback": FeedbackConfig,
            "policy": PolicyConfig,
            "slate": SlateConfig,
            "evaluation": EvaluationConfig,
            "storage": StorageConfig,
        }

        for field_name, expected_type in expected_types.items():
            value = getattr(self, field_name)

            if not isinstance(value, expected_type):
                raise ValueError(
                    f"{field_name} must be an instance of {expected_type.__name__}."
                )
