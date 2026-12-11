"""Fit simulated-user anchors from real interaction histories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import (
    validate_boolean,
    validate_positive_integer,
)
from closet_canvas.rl_recommender.types import validate_finite_number
from closet_canvas.sim.personas import normalize_rows

DEFAULT_MIN_ITEMS = 3
DEFAULT_MIN_RATING = 4.0
DEFAULT_CENTER = True


@dataclass(frozen=True, slots=True)
class UserFit:
    user_id: str
    anchor: tuple[float, ...]
    items: int
    concentration: float
    stability: float | None


@dataclass(frozen=True, slots=True)
class Calibration:
    offset: tuple[float, ...]
    users: tuple[UserFit, ...]


def fit_calibration(
    catalog: ProductCatalog,
    interactions: pl.DataFrame,
    *,
    min_items: int = DEFAULT_MIN_ITEMS,
    min_rating: float = DEFAULT_MIN_RATING,
    center: bool = DEFAULT_CENTER,
) -> Calibration:
    """Remove the catalog mean normalized embedding when `center` is True because
    raw image embeddings share a common component that compresses pair cosines.
    """
    validated_min_items = validate_positive_integer(min_items, "min_items")
    validated_min_rating = validate_finite_number(min_rating, "min_rating")
    validated_center = validate_boolean(center, "center")

    required = {"user_id", "parent_asin", "timestamp", "rating"}
    missing = required.difference(interactions.columns)
    if missing:
        raise ValueError(f"interactions is missing columns: {sorted(missing)}")
    for column in ("user_id", "parent_asin", "timestamp"):
        column_dtype = interactions.schema[column]
        if column_dtype != pl.Null and column_dtype.is_nested():
            raise ValueError(f"{column} column must contain scalar values.")
    rating_dtype = interactions.schema["rating"]
    if rating_dtype != pl.Null and not rating_dtype.is_numeric():
        raise ValueError("rating column must be numeric.")

    matrix = normalize_rows(np.asarray(catalog.embeddings, dtype=np.float64))
    offset = matrix.mean(axis=0) if validated_center else np.zeros(matrix.shape[1])
    space = normalize_rows(matrix - offset)

    filtered = (
        interactions.drop_nulls(
            subset=["user_id", "parent_asin", "timestamp", "rating"]
        )
        .filter(pl.col("user_id").cast(pl.String).str.strip_chars() != "")
        .with_columns(
            pl.col("parent_asin").cast(pl.String),
            pl.col("rating").cast(pl.Float64),
        )
        .filter(pl.col("rating").is_finite())
        .filter(pl.col("parent_asin").is_in(catalog.product_ids))
        .sort(["user_id", "timestamp"], maintain_order=True)
        .unique(subset=["user_id", "parent_asin"], keep="last", maintain_order=True)
        .filter(pl.col("rating") >= validated_min_rating)
    )

    fits: list[UserFit] = []
    for (user_id,), group in filtered.group_by(["user_id"], maintain_order=True):
        rows = group.to_dicts()
        if len(rows) < validated_min_items:
            continue

        indices = [catalog.product_to_index[row["parent_asin"]] for row in rows]
        vectors = space[indices]
        weights = np.array(
            [row["rating"] - validated_min_rating + 1.0 for row in rows],
            dtype=np.float64,
        )
        weighted_sum = (vectors * weights[:, None]).sum(axis=0)
        if np.linalg.norm(weighted_sum) == 0.0:
            continue

        anchor = normalize_rows(weighted_sum)
        concentration = float(
            np.clip(np.average(vectors @ anchor, weights=weights), -1.0, 1.0)
        )

        stability = None
        if len(vectors) >= 4:
            half = len(vectors) // 2
            first_sum = (vectors[:half] * weights[:half, None]).sum(axis=0)
            second_sum = (vectors[half:] * weights[half:, None]).sum(axis=0)
            if np.linalg.norm(first_sum) > 0.0 and np.linalg.norm(second_sum) > 0.0:
                first = normalize_rows(first_sum)
                second = normalize_rows(second_sum)
                stability = float(np.clip(np.dot(first, second), -1.0, 1.0))

        fits.append(
            UserFit(
                user_id=str(user_id),
                anchor=tuple(float(value) for value in anchor),
                items=len(rows),
                concentration=concentration,
                stability=stability,
            )
        )

    return Calibration(
        offset=tuple(float(value) for value in offset), users=tuple(fits)
    )


def summarize(calibration: Calibration) -> dict[str, float | int | None]:
    users = calibration.users
    if not users:
        return {
            "users": 0,
            "items_median": None,
            "concentration_median": None,
            "concentration_p10": None,
            "concentration_p90": None,
            "stability_median": None,
            "stability_p10": None,
            "stability_p90": None,
            "stability_users": 0,
        }

    concentration = np.array([user.concentration for user in users])
    stability = np.array(
        [user.stability for user in users if user.stability is not None]
    )
    return {
        "users": len(users),
        "items_median": float(np.median([user.items for user in users])),
        "concentration_median": float(np.median(concentration)),
        "concentration_p10": float(np.quantile(concentration, 0.1)),
        "concentration_p90": float(np.quantile(concentration, 0.9)),
        "stability_median": float(np.median(stability)) if len(stability) else None,
        "stability_p10": float(np.quantile(stability, 0.1)) if len(stability) else None,
        "stability_p90": float(np.quantile(stability, 0.9)) if len(stability) else None,
        "stability_users": int(len(stability)),
    }
