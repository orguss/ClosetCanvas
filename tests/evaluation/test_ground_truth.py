"""Tests for metadata-aware, non-circular ground-truth utility terms."""

import numpy as np
import pytest

from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.evaluation.domain.ground_truth import (
    GroundTruthConfig,
    build_item_bias,
    item_nuisance,
)
from closet_canvas.evaluation.domain.personas import PROFILES, SyntheticUser

EMBEDDINGS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


@pytest.fixture
def catalog() -> ProductCatalog:
    product_ids = [f"p{index:02d}" for index in range(len(EMBEDDINGS))]
    metadata = [
        {
            "parent_asin": product_id,
            "title": f"Product {index}",
            "department": "Men" if index < 2 else "Women",
            "clothing_type": "shirt" if index % 2 == 0 else "dress",
        }
        for index, product_id in enumerate(product_ids)
    ]
    return ProductCatalog(
        embeddings=EMBEDDINGS,
        product_ids=product_ids,
        metadata_records=metadata,
    )


def _user(catalog, bias):
    return SyntheticUser(
        user_id="user-1",
        anchors=catalog.embeddings[[0]],
        profile=PROFILES["stable"],
        seed=3,
        item_bias=bias,
    )


def test_item_bias_is_seeded_and_catalog_aligned(catalog) -> None:
    nuisance = item_nuisance(len(catalog), nuisance_scale=0.2, seed=5)

    first = build_item_bias(
        catalog,
        attribute_rng=np.random.default_rng(9),
        nuisance=nuisance,
        config=GroundTruthConfig(),
    )
    second = build_item_bias(
        catalog,
        attribute_rng=np.random.default_rng(9),
        nuisance=nuisance,
        config=GroundTruthConfig(),
    )

    assert first.shape == (len(catalog),)
    np.testing.assert_array_equal(first, second)


def test_attribute_effects_are_additive_over_metadata(catalog) -> None:
    # Items: 0 Men/shirt, 1 Men/dress, 2 Women/shirt, 3 Women/dress.
    bias = build_item_bias(
        catalog,
        attribute_rng=np.random.default_rng(1),
        nuisance=np.zeros(len(catalog)),
        config=GroundTruthConfig(),
    )

    # Additive: the shirt-minus-dress gap is the same within each department.
    assert bias[0] - bias[1] == pytest.approx(bias[2] - bias[3])


def test_item_nuisance_is_fixed_by_seed(catalog) -> None:
    np.testing.assert_array_equal(
        item_nuisance(len(catalog), nuisance_scale=0.2, seed=5),
        item_nuisance(len(catalog), nuisance_scale=0.2, seed=5),
    )


def test_bias_changes_utility_away_from_pure_cosine(catalog) -> None:
    bias = np.array([0.0, 0.0, 0.5, -0.5])
    plain = _user(catalog, bias=None).utilities(catalog.embeddings)
    biased = _user(catalog, bias=bias).utilities(
        catalog.embeddings, bias=bias[[0, 1, 2, 3]]
    )

    assert not np.allclose(plain, biased)
    assert biased[2] - plain[2] == pytest.approx(0.5)


def test_bias_for_maps_product_ids_to_catalog_rows(catalog) -> None:
    catalog_bias = np.array([0.1, 0.2, 0.3, 0.4])
    user = _user(catalog, bias=catalog_bias)

    np.testing.assert_allclose(
        user.bias_for(catalog, ["p03", "p00"]),
        [0.4, 0.1],
    )


def test_bias_for_is_none_without_item_bias(catalog) -> None:
    assert _user(catalog, bias=None).bias_for(catalog, ["p00"]) is None


def test_bias_must_match_catalog_length(catalog) -> None:
    user = _user(catalog, bias=np.zeros(3))

    with pytest.raises(ValueError, match="item_bias"):
        user.bias_for(catalog, ["p00"])


def test_attractor_adds_exact_boost_only_to_target_type(catalog) -> None:
    # Items 0 and 2 are shirts, 1 and 3 are dresses.
    nuisance = np.zeros(len(catalog))
    plain = build_item_bias(
        catalog,
        attribute_rng=np.random.default_rng(1),
        nuisance=nuisance,
        config=GroundTruthConfig(),
    )
    attracted = build_item_bias(
        catalog,
        attribute_rng=np.random.default_rng(1),
        nuisance=nuisance,
        config=GroundTruthConfig(attractor_clothing_type="shirt", attractor_bias=0.3),
    )

    difference = attracted - plain
    assert difference[[0, 2]] == pytest.approx([0.3, 0.3])
    assert difference[[1, 3]] == pytest.approx([0.0, 0.0])


def test_default_config_has_no_attractor(catalog) -> None:
    config = GroundTruthConfig()

    assert config.attractor_clothing_type is None
    assert config.attractor_bias == 0.0


def test_attractor_bias_requires_a_type() -> None:
    with pytest.raises(ValueError, match="attractor_clothing_type"):
        GroundTruthConfig(attractor_bias=0.3)


def test_attractor_must_match_some_item(catalog) -> None:
    with pytest.raises(ValueError, match="matches no catalog item"):
        build_item_bias(
            catalog,
            attribute_rng=np.random.default_rng(1),
            nuisance=np.zeros(len(catalog)),
            config=GroundTruthConfig(
                attractor_clothing_type="coat", attractor_bias=0.3
            ),
        )


def test_new_profiles_are_defined() -> None:
    assert PROFILES["learner_drift"].drift_rate == 0.0
    assert PROFILES["two_mode"].anchors == 2
