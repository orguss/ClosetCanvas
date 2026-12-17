"""Ground-truth utility terms that an embedding-only model cannot recover.

Simulated utility is the sum of three parts:

1. cosine similarity between the item embedding and the user's latent anchors
   (the part a learner can recover from embeddings);
2. per-user metadata effects for ``department`` and ``clothing_type``, which
   an embedding-only model misses unless the embedding encodes them;
3. per-item nuisance fixed for the catalog, shared by every user, so the
   ranking is not a pure function of the embedding.

Choice noise is added separately by ``SyntheticUser.rank``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.types import validate_finite_number

ATTRIBUTE_FIELDS = ("department", "clothing_type")
UNKNOWN_LEVEL = "unknown"


@dataclass(frozen=True, slots=True)
class GroundTruthConfig:
    """Scales of the metadata and nuisance terms added to embedding cosine."""

    attribute_scale: float = 0.3
    nuisance_scale: float = 0.2
    # Attractor: every item of this clothing type gets a fixed utility boost that
    # the user's rankings reward. The embedding can only move the learner toward it
    # if the boost is absorbed into the preference direction. None = no attractor.
    attractor_clothing_type: str | None = None
    attractor_bias: float = 0.0

    def __post_init__(self) -> None:
        if self.attractor_clothing_type is not None and (
            not isinstance(self.attractor_clothing_type, str)
            or not self.attractor_clothing_type.strip()
        ):
            raise ValueError("attractor_clothing_type must be a non-empty string.")
        object.__setattr__(
            self,
            "attractor_bias",
            validate_finite_number(self.attractor_bias, "attractor_bias", minimum=0.0),
        )
        if self.attractor_bias > 0.0 and self.attractor_clothing_type is None:
            raise ValueError("attractor_bias requires attractor_clothing_type.")
        object.__setattr__(
            self,
            "attribute_scale",
            validate_finite_number(
                self.attribute_scale,
                "attribute_scale",
                minimum=0.0,
            ),
        )
        object.__setattr__(
            self,
            "nuisance_scale",
            validate_finite_number(
                self.nuisance_scale,
                "nuisance_scale",
                minimum=0.0,
            ),
        )


def item_nuisance(
    count: int,
    *,
    nuisance_scale: float,
    seed: int,
) -> NDArray[np.float64]:
    """Return one nuisance value per catalog item, fixed by ``seed``."""
    if count <= 0:
        raise ValueError("count must be positive.")
    return np.random.default_rng(seed).normal(0.0, nuisance_scale, size=count)


def build_item_bias(
    catalog: ProductCatalog,
    *,
    attribute_rng: np.random.Generator,
    nuisance: NDArray[np.float64],
    config: GroundTruthConfig,
) -> NDArray[np.float64]:
    """Return a catalog-aligned utility term for one simulated user.

    Each metadata level gets one effect drawn from ``attribute_rng``. An item's
    term is the sum of its level effects plus its nuisance value. Items missing
    a field share one unknown level.
    """
    count = len(catalog.product_ids)
    nuisance_vector = np.asarray(nuisance, dtype=np.float64)

    if nuisance_vector.shape != (count,):
        raise ValueError("nuisance must contain one value per catalog item.")

    bias = nuisance_vector.copy()

    for field_name in ATTRIBUTE_FIELDS:
        levels = [
            str(catalog.get_metadata(product_id).get(field_name) or UNKNOWN_LEVEL)
            for product_id in catalog.product_ids
        ]
        unique_levels = sorted(set(levels))
        level_index = {level: index for index, level in enumerate(unique_levels)}
        effects = attribute_rng.normal(
            0.0,
            config.attribute_scale,
            size=len(unique_levels),
        )
        bias += effects[[level_index[level] for level in levels]]

    if config.attractor_clothing_type is not None and config.attractor_bias > 0.0:
        clothing = [
            str(catalog.get_metadata(product_id).get("clothing_type") or UNKNOWN_LEVEL)
            for product_id in catalog.product_ids
        ]
        attracted = np.asarray(
            [level == config.attractor_clothing_type for level in clothing],
            dtype=bool,
        )
        if not attracted.any():
            raise ValueError("attractor_clothing_type matches no catalog item.")
        bias[attracted] += config.attractor_bias

    return bias
