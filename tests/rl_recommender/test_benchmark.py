"""Tests for the paired policy benchmark."""

import json

import numpy as np
import pytest

from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.evaluation.application import benchmark
from closet_canvas.evaluation.application.benchmark import (
    BenchmarkConfig,
    comparisons_for,
    manifest,
    run_benchmark,
    summarize,
    unit_setup,
)
from closet_canvas.evaluation.domain.ground_truth import item_nuisance

EMBEDDINGS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.1, 0.9, 0.0, 0.0],
        [0.0, 0.8, 0.2, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.1, 0.9, 0.0],
        [0.0, 0.0, 0.8, 0.2],
        [0.0, 0.0, 0.0, 1.0],
        [0.1, 0.0, 0.0, 0.9],
        [0.0, 0.1, 0.0, 0.8],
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
            "department": "Men" if index % 2 == 0 else "Women",
            "clothing_type": "shirt" if index % 3 else "dress",
        }
        for index, product_id in enumerate(product_ids)
    ]
    return ProductCatalog(
        embeddings=EMBEDDINGS,
        product_ids=product_ids,
        metadata_records=metadata,
    )


def _config(**overrides) -> BenchmarkConfig:
    values = {
        "personas": ("stable", "narrow"),
        "policies": ("random", "greedy", "linucb"),
        "users_per_persona": 2,
        "seeds": (1, 2),
        "rounds": 3,
        "candidate_pool": len(EMBEDDINGS),
        "bootstrap_resamples": 200,
    }
    values.update(overrides)
    return BenchmarkConfig(**values)


def test_grid_shapes_match_units_and_rounds(catalog) -> None:
    config = _config()

    result = run_benchmark(catalog, config)

    units = len(config.seeds) * config.users_per_persona
    for policy in config.policies:
        for persona in config.personas:
            metrics = result.rounds_metrics[(policy, persona)]
            assert metrics["regret"].shape == (units, config.rounds)
            assert result.coverage[(policy, persona)].shape == (units,)


def test_run_is_deterministic_under_fixed_seeds(catalog) -> None:
    config = _config()

    first = summarize(run_benchmark(catalog, config))
    second = summarize(run_benchmark(catalog, config))

    assert first == second


def test_parallel_workers_match_serial_results(catalog) -> None:
    config = _config(personas=("stable",), users_per_persona=2)

    serial = summarize(run_benchmark(catalog, config, workers=1))
    parallel = summarize(run_benchmark(catalog, config, workers=2))

    assert serial == parallel


def test_unit_setup_is_independent_of_policy(catalog) -> None:
    nuisance = item_nuisance(len(catalog.product_ids), nuisance_scale=0.2, seed=0)
    config = _config()

    first = unit_setup(
        catalog,
        "stable",
        seed=1,
        persona_index=0,
        user_index=0,
        config=config,
        nuisance=nuisance,
    )
    second = unit_setup(
        catalog,
        "stable",
        seed=1,
        persona_index=0,
        user_index=0,
        config=config,
        nuisance=nuisance,
    )

    np.testing.assert_array_equal(first.anchors, second.anchors)
    assert first.user_seed == second.user_seed
    assert first.recommender_seed == second.recommender_seed
    np.testing.assert_array_equal(first.item_bias, second.item_bias)


def test_summary_reports_holm_adjusted_comparisons(catalog) -> None:
    summary = summarize(run_benchmark(catalog, _config()))

    rows = summary["comparisons"]
    # Two personas x (greedy-random, linucb-random, linucb-greedy).
    assert len(rows) == 6
    for row in rows:
        assert row["ci_low"] <= row["mean_difference"] <= row["ci_high"]
        assert 0.0 < row["p_raw"] <= 1.0
        assert row["p_raw"] <= row["p_holm"] <= 1.0
    assert summary["primary_round"] == 3


def test_random_only_grid_has_no_comparisons(catalog) -> None:
    summary = summarize(run_benchmark(catalog, _config(policies=("random",))))

    assert summary["comparisons"] == []


def test_no_comparisons_without_random_baseline() -> None:
    assert comparisons_for(("greedy", "linucb")) == ()


def test_comparisons_pair_each_policy_with_random() -> None:
    assert comparisons_for(("random", "greedy", "linucb")) == (
        ("greedy", "random"),
        ("linucb", "random"),
        ("linucb", "greedy"),
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"personas": ("unknown",)}, "personas"),
        ({"policies": ("greedy", "linucb")}, "baseline"),
        ({"rounds": 0}, "rounds"),
        ({"seeds": (1, 1)}, "seeds"),
        ({"primary_round": 9}, "primary_round"),
    ],
)
def test_config_rejects_invalid_grid(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**overrides)


def test_config_from_mapping_round_trips_and_hashes_stably() -> None:
    data = {
        "personas": ["stable"],
        "policies": ["random", "greedy"],
        "users_per_persona": 3,
        "seeds": [4, 5],
        "rounds": 2,
        "ground_truth": {"attribute_scale": 0.1},
    }

    first = BenchmarkConfig.from_mapping(data)
    second = BenchmarkConfig.from_mapping(json.loads(json.dumps(data)))

    assert first.ground_truth.attribute_scale == 0.1
    assert first.digest() == second.digest()


def test_manifest_records_seeds_and_config_hash(tmp_path) -> None:
    catalog_manifest = tmp_path / "manifest.json"
    catalog_manifest.write_text('{"model": "x"}', encoding="utf-8")
    config = _config()

    record = manifest(config, git_sha="abc123", catalog_manifest=catalog_manifest)

    assert record["git_sha"] == "abc123"
    assert record["seeds"] == [1, 2]
    assert record["config_sha256"] == config.digest()
    assert len(record["catalog_manifest_sha256"]) == 64


@pytest.mark.parametrize(
    "override",
    [
        {"exploration_rate": 1.5},
        {"temperature": -0.1},
        {"embedding_dimension": 512},
    ],
)
def test_benchmark_config_rejects_invalid_sweep_values(override) -> None:
    from closet_canvas.evaluation.application.benchmark import BenchmarkConfig

    base = {
        "personas": ("stable",),
        "policies": ("random", "greedy"),
        "users_per_persona": 2,
        "seeds": (1,),
        "rounds": 3,
    }
    with pytest.raises(ValueError):
        BenchmarkConfig(**base, **override)


def test_summary_reports_retention_only_with_onboarding(catalog) -> None:
    without = summarize(run_benchmark(catalog, _config(onboard=False)))
    with_onboarding = summarize(run_benchmark(catalog, _config(onboard=True)))

    for row in without["policies"]:
        assert row["anchor_retention_primary_mean"] is None
        assert 0.0 <= row["reinforcement_share"] <= 1.0
    for row in with_onboarding["policies"]:
        assert 0.0 <= row["anchor_retention_primary_mean"] <= 1.0
        assert row["drift_mean"] is not None


def test_config_rejects_dpp_with_a_sampling_temperature() -> None:
    with pytest.raises(ValueError, match="dpp"):
        _config(slate_method="dpp", temperature=0.5)


def test_benchmark_builds_slates_with_the_configured_options(
    catalog, monkeypatch
) -> None:
    built = []
    real_build = benchmark.build_recommender

    def recording_build(*args, **kwargs):
        recommender = real_build(*args, **kwargs)
        built.append(recommender.slate_builder.config)
        return recommender

    monkeypatch.setattr(benchmark, "build_recommender", recording_build)

    run_benchmark(
        catalog,
        _config(
            policies=("greedy",),
            pool_strata=2,
            exposure_penalty=0.5,
            slate_method="dpp",
        ),
    )

    assert {(c.pool_strata, c.exposure_penalty, c.slate_method) for c in built} == {
        (2, 0.5, "dpp")
    }
