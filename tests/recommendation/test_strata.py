"""Tests for the stratified candidate pool."""

from __future__ import annotations

import numpy as np
import pytest

from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.recommendation.adapters.memory import InMemoryStorage
from closet_canvas.recommendation.application.factory import (
    build_recommender_from_configs,
)
from closet_canvas.recommendation.domain.config import PolicyConfig, SlateConfig
from closet_canvas.recommendation.domain.strata import assign_strata

# Two clear directions: items 0-3 near x-axis, items 4-7 near y-axis.
TWO_GROUPS = np.array(
    [
        [1.0, 0.0],
        [0.98, 0.05],
        [0.95, 0.1],
        [0.99, -0.02],
        [0.0, 1.0],
        [0.05, 0.98],
        [0.1, 0.95],
        [-0.02, 0.99],
    ],
    dtype=np.float32,
)


def test_assign_strata_separates_two_groups() -> None:
    labels = assign_strata(TWO_GROUPS, clusters=2, seed=0)

    assert len(set(labels[:4].tolist())) == 1
    assert len(set(labels[4:].tolist())) == 1
    assert labels[0] != labels[4]


def test_assign_strata_is_deterministic_per_seed() -> None:
    first = assign_strata(TWO_GROUPS, clusters=2, seed=3)
    second = assign_strata(TWO_GROUPS, clusters=2, seed=3)

    assert np.array_equal(first, second)


def test_single_stratum_is_all_zero() -> None:
    assert assign_strata(TWO_GROUPS, clusters=1, seed=0).tolist() == [0] * 8


def test_assign_strata_rejects_zero_vectors() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        assign_strata(np.zeros((3, 2)), clusters=2, seed=0)


def test_pool_strata_default_is_one() -> None:
    assert SlateConfig().pool_strata == 1


def test_pool_strata_rejects_exploration_combination() -> None:
    with pytest.raises(ValueError, match="exploration_rate"):
        SlateConfig(pool_strata=2, exploration_rate=0.2)


def _catalog() -> ProductCatalog:
    product_ids = [f"p{index}" for index in range(len(TWO_GROUPS))]
    metadata = [
        {
            "parent_asin": pid,
            "title": pid,
            "department": "Men",
            "clothing_type": "shirt",
        }
        for pid in product_ids
    ]
    return ProductCatalog(
        embeddings=TWO_GROUPS, product_ids=product_ids, metadata_records=metadata
    )


def test_stratified_pool_covers_both_groups() -> None:
    catalog = _catalog()
    recommender = build_recommender_from_configs(
        catalog,
        InMemoryStorage(),
        policy_config=PolicyConfig(name="linucb"),
        slate_config=SlateConfig(size=2, candidate_pool_size=4, pool_strata=2),
        seed=1,
    )
    query = np.array([1.0, 0.0], dtype=np.float32)

    pool = recommender.build_candidate_pool(query_embedding=query)

    indices = {int(pid[1:]) for pid in pool}
    assert indices & {0, 1, 2, 3}
    assert indices & {4, 5, 6, 7}
    assert len(pool) <= 4


def test_nearest_only_pool_does_not_cover_both_groups() -> None:
    catalog = _catalog()
    recommender = build_recommender_from_configs(
        catalog,
        InMemoryStorage(),
        policy_config=PolicyConfig(name="linucb"),
        slate_config=SlateConfig(size=2, candidate_pool_size=4, pool_strata=1),
        seed=1,
    )
    query = np.array([1.0, 0.0], dtype=np.float32)

    pool = recommender.build_candidate_pool(query_embedding=query)

    assert {int(pid[1:]) for pid in pool} <= {0, 1, 2, 3}


def test_exposure_penalty_needs_strata() -> None:
    with pytest.raises(ValueError, match="pool_strata"):
        SlateConfig(exposure_penalty=0.5)


def test_exposure_penalty_pushes_down_overexposed_cluster() -> None:
    from collections import Counter

    catalog = _catalog()
    recommender = build_recommender_from_configs(
        catalog,
        InMemoryStorage(),
        policy_config=PolicyConfig(name="linucb"),
        slate_config=SlateConfig(
            size=2, candidate_pool_size=8, pool_strata=2, exposure_penalty=1.0
        ),
        seed=1,
    )
    candidates = tuple(catalog.product_ids)
    penalties = recommender._penalties(
        candidate_ids=candidates,
        shown=Counter({"p0": 3, "p1": 1}),
        is_random=False,
    )

    # All exposure sits in the x-group, so its items are penalised more than y-group items.
    assert penalties["p0"] > penalties["p4"]
    assert penalties["p4"] == pytest.approx(0.0)


def test_no_penalties_by_default() -> None:
    from collections import Counter

    catalog = _catalog()
    recommender = build_recommender_from_configs(
        catalog,
        InMemoryStorage(),
        policy_config=PolicyConfig(name="linucb"),
        slate_config=SlateConfig(size=2, candidate_pool_size=8),
        seed=1,
    )

    assert (
        recommender._penalties(
            candidate_ids=tuple(catalog.product_ids),
            shown=Counter({"p0": 3}),
            is_random=False,
        )
        is None
    )
