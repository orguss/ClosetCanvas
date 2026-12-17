"""Configuration models for the Closet Canvas recommender."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from closet_canvas.rl_recommender.types import validate_finite_number


def validate_positive_integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")

    return value


def validate_boolean(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean.")

    return value


def validate_path(value: str | Path, field_name: str) -> Path:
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


PREFERENCE_VARIANTS = frozenset({"gradient", "sgd_decay", "map_refit"})


@dataclass(frozen=True, slots=True)
class PreferenceConfig:
    """Configure user preference estimation."""

    learning_rate: float = 0.1
    optimization_steps: int = 100
    regularization: float = 0.01
    initialization: str = "zero"
    # "gradient": descent on this round's pairs from the stored state.
    # "sgd_decay": one pass of per-pair SGD, step learning_rate / (1 + decay * n).
    # "map_refit": refit from zero on all of the user's stored pairs.
    variant: str = "gradient"
    decay: float = 0.0
    # Strength of the pull toward the onboarding prior (gradient variant only).
    # 0 keeps the zero-centred ridge term (current behaviour).
    prior_strength: float = 0.0
    # Largest L2 change of the preference per ranking after onboarding. 0 = no cap.
    max_step: float = 0.0
    # Weight of pairs from a ranking that equals the displayed order (no change).
    # 1.0 keeps current behaviour; 0.0 skips the learning step for those rankings.
    no_change_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.variant not in PREFERENCE_VARIANTS:
            raise ValueError(
                f"variant must be one of {sorted(PREFERENCE_VARIANTS)}; got {self.variant!r}."
            )

        object.__setattr__(
            self,
            "prior_strength",
            validate_finite_number(self.prior_strength, "prior_strength", minimum=0.0),
        )

        object.__setattr__(
            self,
            "max_step",
            validate_finite_number(self.max_step, "max_step", minimum=0.0),
        )

        object.__setattr__(
            self,
            "no_change_weight",
            validate_finite_number(
                self.no_change_weight, "no_change_weight", minimum=0.0, maximum=1.0
            ),
        )

        if self.no_change_weight < 1.0 and self.variant not in (
            "gradient",
            "sgd_decay",
        ):
            raise ValueError(
                "no_change_weight below 1 is only supported by the gradient "
                "and sgd_decay variants."
            )

        if self.prior_strength > 0.0 and self.variant != "gradient":
            raise ValueError(
                "prior_strength is only supported by the gradient variant."
            )

        object.__setattr__(
            self,
            "decay",
            validate_finite_number(self.decay, "decay", minimum=0.0),
        )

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
        valid_policies = {"linucb", "btucb", "greedy", "random"}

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
    temperature: float = 0.0
    exploration_rate: float = 0.0
    # Score penalty per earlier showing of a product (0 disables the soft penalty).
    repeat_penalty: float = 0.0
    # Hard cap: a product is not offered again once shown this many times.
    max_showings: int = 2
    # Candidate pool drawn from this many catalog clusters (1 = nearest-only pool).
    pool_strata: int = 1
    # Penalty per unit of a candidate's cluster share among products already shown
    # to this user (0 disables). Uses the same clusters as pool_strata.
    exposure_penalty: float = 0.0
    # "mmr": relevance with diversity weight (default). "dpp": greedy MAP determinantal
    # point process (Chen et al., 2018). DPP is deterministic, so it needs temperature 0.
    slate_method: str = "mmr"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "size",
            validate_positive_integer(self.size, "size"),
        )

        object.__setattr__(
            self,
            "pool_strata",
            validate_positive_integer(self.pool_strata, "pool_strata"),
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

        # 0 selects the deterministic argmax; > 0 samples a softmax over slots.
        object.__setattr__(
            self,
            "temperature",
            validate_finite_number(
                self.temperature,
                "temperature",
                minimum=0.0,
            ),
        )

        # Share of the candidate pool drawn uniformly at random (0 disables).
        object.__setattr__(
            self,
            "exploration_rate",
            validate_finite_number(
                self.exploration_rate,
                "exploration_rate",
                minimum=0.0,
                maximum=1.0,
            ),
        )

        object.__setattr__(
            self,
            "repeat_penalty",
            validate_finite_number(
                self.repeat_penalty,
                "repeat_penalty",
                minimum=0.0,
            ),
        )

        object.__setattr__(
            self,
            "max_showings",
            validate_positive_integer(self.max_showings, "max_showings"),
        )

        object.__setattr__(
            self,
            "exposure_penalty",
            validate_finite_number(
                self.exposure_penalty, "exposure_penalty", minimum=0.0
            ),
        )
        if self.slate_method not in ("mmr", "dpp"):
            raise ValueError("slate_method must be 'mmr' or 'dpp'.")
        if self.slate_method == "dpp" and self.temperature > 0.0:
            raise ValueError(
                "slate_method 'dpp' is deterministic and needs temperature 0."
            )

        if self.exposure_penalty > 0.0 and self.pool_strata < 2:
            raise ValueError("exposure_penalty needs pool_strata of at least 2.")

        if self.pool_strata > 1 and self.exploration_rate > 0.0:
            raise ValueError(
                "pool_strata above 1 cannot be combined with exploration_rate."
            )


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Configure persistent recommender storage."""

    directory: Path = Path("data/rl_recommender")

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "directory",
            validate_path(self.directory, "directory"),
        )
