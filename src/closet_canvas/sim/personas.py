"""Simulated users that rank recommendation slates from a latent preference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import validate_positive_integer
from closet_canvas.rl_recommender.slate import SlateBuilder
from closet_canvas.rl_recommender.types import (
    normalize_ids,
    validate_finite_number,
    validate_id,
    validate_nonnegative_integer,
)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms == 0.0, 1.0, norms)


def _as_float_array(values: object, field_name: str) -> np.ndarray:
    array = np.asarray(values)
    if (
        array.dtype == np.bool_
        or not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise ValueError(f"{field_name} must contain real numeric values.")
    return array.astype(np.float64, copy=False)


@dataclass(frozen=True, slots=True)
class PersonaProfile:
    name: str
    anchors: int = 1
    drift_rate: float = 0.0
    temperature: float = 0.05
    swap_probability: float = 0.0

    def __post_init__(self) -> None:
        validate_id(self.name, "name")
        validate_positive_integer(self.anchors, "anchors")
        object.__setattr__(
            self,
            "drift_rate",
            validate_finite_number(
                self.drift_rate, "drift_rate", minimum=0.0, maximum=1.0
            ),
        )
        temperature = validate_finite_number(self.temperature, "temperature")
        if temperature <= 0.0:
            raise ValueError("temperature must be greater than zero.")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(
            self,
            "swap_probability",
            validate_finite_number(
                self.swap_probability,
                "swap_probability",
                minimum=0.0,
                maximum=1.0,
            ),
        )


PROFILES: dict[str, PersonaProfile] = {
    "stable": PersonaProfile(name="stable"),
    "evolving": PersonaProfile(name="evolving", drift_rate=0.1),
    "narrow": PersonaProfile(name="narrow", temperature=0.01),
    "diverse": PersonaProfile(name="diverse", anchors=3, temperature=0.1),
    "noisy": PersonaProfile(name="noisy", temperature=0.5, swap_probability=0.2),
    # Learner-drift scenario: fixed narrow truth, no true-taste drift. Drift can only
    # come from the learner (see the attractor in the drift benchmark config).
    "learner_drift": PersonaProfile(name="learner_drift", temperature=0.01),
    # Two-mode scenario: two latent anchors that a single vector must cover (H4).
    "two_mode": PersonaProfile(name="two_mode", anchors=2, temperature=0.05),
}


class SyntheticUser:
    def __init__(
        self,
        user_id: str,
        anchors: np.ndarray,
        profile: PersonaProfile,
        *,
        seed: int,
        department: str | None = None,
        offset: Sequence[float] | np.ndarray | None = None,
        item_bias: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        validate_id(user_id, "user_id")
        validate_nonnegative_integer(seed, "seed")
        if department is not None:
            validate_id(department, "department")

        matrix = _as_float_array(anchors, "anchors")
        if (
            matrix.ndim != 2
            or matrix.shape[0] != profile.anchors
            or matrix.shape[1] == 0
            or not np.isfinite(matrix).all()
            or not (np.linalg.norm(matrix, axis=1) > 0.0).all()
        ):
            raise ValueError(
                "anchors must be finite with shape (profile.anchors, dimension) "
                "and non-zero rows."
            )

        self.offset: np.ndarray | None = None
        if offset is not None:
            offset_vector = _as_float_array(offset, "offset")
            if (
                offset_vector.ndim != 1
                or offset_vector.shape[0] != matrix.shape[1]
                or not np.isfinite(offset_vector).all()
            ):
                raise ValueError(
                    "offset must be a finite 1-D vector matching anchor dimension."
                )
            self.offset = offset_vector.copy()

        self.item_bias: np.ndarray | None = None
        if item_bias is not None:
            bias_vector = _as_float_array(item_bias, "item_bias")
            if bias_vector.ndim != 1 or not np.isfinite(bias_vector).all():
                raise ValueError("item_bias must be a finite 1-D vector.")
            self.item_bias = bias_vector.copy()

        self.user_id = user_id
        self.profile = profile
        self.department = department
        self.anchors = normalize_rows(matrix)
        self.rng = np.random.default_rng(seed)
        self._drift_targets = normalize_rows(self.rng.normal(size=matrix.shape))

    @property
    def preference(self) -> np.ndarray:
        if len(self.anchors) != 1:
            raise ValueError(
                "multi-anchor users have no single preference vector; "
                "use anchors or recovery_cosine."
            )
        return self.anchors[0].copy()

    def recovery_cosine(self, estimate: tuple[float, ...] | np.ndarray | None) -> float:
        if estimate is None:
            return 0.0
        vector = _as_float_array(estimate, "estimate")
        if (
            vector.ndim != 1
            or vector.shape[0] != self.anchors.shape[1]
            or not np.isfinite(vector).all()
        ):
            raise ValueError(
                "estimate must be a finite 1-D vector matching anchor dimension."
            )
        if np.linalg.norm(vector) == 0.0:
            return 0.0
        return max(
            SlateBuilder.cosine_similarity(vector, anchor) for anchor in self.anchors
        )

    def bias_for(
        self,
        catalog: ProductCatalog,
        product_ids: Sequence[str],
    ) -> np.ndarray | None:
        """Return the catalog-aligned item bias for ``product_ids`` (row order)."""
        if self.item_bias is None:
            return None
        if self.item_bias.shape[0] != len(catalog.product_ids):
            raise ValueError("item_bias must contain one value per catalog item.")
        indices = np.asarray(
            [catalog.get_embedding_index(product_id) for product_id in product_ids],
            dtype=np.int64,
        )
        return self.item_bias[indices]

    def utilities(
        self,
        embeddings: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> np.ndarray:
        raw = _as_float_array(embeddings, "embeddings")
        if (
            raw.ndim != 2
            or raw.shape[1] != self.anchors.shape[1]
            or not np.isfinite(raw).all()
        ):
            raise ValueError(
                "embeddings must be finite with shape (n_items, dimension) "
                "and non-zero rows."
            )
        if raw.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if not (np.linalg.norm(raw, axis=1) > 0.0).all():
            raise ValueError(
                "embeddings must be finite with shape (n_items, dimension) "
                "and non-zero rows."
            )
        matrix = normalize_rows(raw)
        if self.offset is not None:
            matrix = normalize_rows(matrix - self.offset)
        utility = (matrix @ self.anchors.T).max(axis=1)
        if bias is None:
            return utility
        bias_vector = _as_float_array(bias, "bias")
        if bias_vector.shape != utility.shape or not np.isfinite(bias_vector).all():
            raise ValueError("bias must be finite with one value per embedding row.")
        return utility + bias_vector

    def rank(
        self,
        product_ids: Sequence[str],
        catalog: ProductCatalog | None = None,
        *,
        embeddings: np.ndarray | None = None,
        bias: np.ndarray | None = None,
    ) -> tuple[str, ...]:
        if isinstance(product_ids, (str, bytes)) or not isinstance(
            product_ids, Sequence
        ):
            raise TypeError("product_ids must be a sequence of product IDs.")
        validated_ids = normalize_ids(product_ids, "product_ids")

        if embeddings is not None:
            matrix = _as_float_array(embeddings, "embeddings")
            if matrix.ndim != 2 or matrix.shape[0] != len(validated_ids):
                raise ValueError("embeddings must have one row per product_id.")
        elif catalog is not None:
            if not validated_ids:
                return ()
            matrix = catalog.get_embeddings(validated_ids)
        else:
            raise ValueError("catalog or embeddings must be provided.")

        if not validated_ids:
            return ()

        logits = self.utilities(matrix, bias) / self.profile.temperature
        scores = logits + self.rng.gumbel(size=len(validated_ids))
        order = np.argsort(-scores)
        ranked = [validated_ids[index] for index in order]

        # Prevent one item from cascading multiple positions in a single pass.
        first = 0
        while first < len(ranked) - 1:
            if self.rng.random() < self.profile.swap_probability:
                ranked[first], ranked[first + 1] = ranked[first + 1], ranked[first]
                first += 2
            else:
                first += 1

        return tuple(ranked)

    def step(self) -> None:
        if self.profile.drift_rate == 0.0:
            return

        rate = self.profile.drift_rate
        mixed = (1.0 - rate) * self.anchors + rate * self._drift_targets
        norms = np.linalg.norm(mixed, axis=-1, keepdims=True)
        self.anchors = np.where(
            norms == 0.0,
            self.anchors,
            mixed / np.where(norms == 0.0, 1.0, norms),
        )
