"""Tests for the synthetic-user experiment runner and CLI."""

import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import StorageConfig
from closet_canvas.rl_recommender.storage import RecommenderStorage
from closet_canvas.sim import (
    PROFILES,
    PersonaProfile,
    load_catalog,
    run_experiment,
    run_profile,
)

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
PRODUCT_IDS = [f"p{index:02d}" for index in range(len(EMBEDDINGS))]


@pytest.fixture
def catalog_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "catalog"
    directory.mkdir()
    pl.DataFrame(
        [
            {
                "parent_asin": product_id,
                "title": f"Product {index}",
                "department": "Men" if index < 6 else "Women",
            }
            for index, product_id in enumerate(PRODUCT_IDS)
        ]
    ).write_parquet(directory / "product_catalog.parquet")
    (directory / "product_ids.json").write_text(
        json.dumps(PRODUCT_IDS), encoding="utf-8"
    )
    np.save(directory / "product_embeddings.npy", EMBEDDINGS)
    return directory


def test_load_catalog_reads_directory(catalog_dir: Path) -> None:
    catalog = load_catalog(catalog_dir)
    assert len(catalog) == 12


def test_load_catalog_reads_custom_embeddings_file(catalog_dir: Path) -> None:
    reduced = np.column_stack(
        [EMBEDDINGS[:, 0] + EMBEDDINGS[:, 2], EMBEDDINGS[:, 1] + EMBEDDINGS[:, 3]]
    )
    np.save(catalog_dir / "embeddings_256.npy", reduced)

    catalog = load_catalog(catalog_dir, embeddings_file="embeddings_256.npy")

    assert catalog.embeddings.shape == (12, 2)


def test_load_catalog_rejects_blank_directory() -> None:
    with pytest.raises(ValueError, match="directory"):
        load_catalog("   ")


@pytest.mark.parametrize("embeddings_file", ["   ", "../evil.npy", "/etc/passwd"])
def test_load_catalog_rejects_invalid_embeddings_file(
    catalog_dir: Path, embeddings_file: str
) -> None:
    with pytest.raises(ValueError, match="embeddings_file"):
        load_catalog(catalog_dir, embeddings_file=embeddings_file)


def test_run_profile_uses_temp_storage_and_computes_metrics(
    catalog_dir: Path,
) -> None:
    catalog = load_catalog(catalog_dir)

    result = run_profile(
        catalog,
        PROFILES["stable"],
        users=2,
        rounds=3,
        candidate_pool=12,
        exploration=0.5,
        slate_size=4,
    )

    assert result.profile == "stable"
    assert result.interaction_count == 3
    assert 0.5 < result.mean_ndcg <= 1.0
    assert result.mean_tau > 0.0
    # Mean is over decision-time rounds, so round 1 (zero preference) lowers it.
    assert result.mean_recovery > 0.0
    assert result.final_recovery > 0.5


def test_run_profile_persists_department_filtered_slates(
    catalog_dir: Path, tmp_path: Path
) -> None:
    catalog = load_catalog(catalog_dir)
    explicit_store = tmp_path / "persisted"

    explicit_result = run_profile(
        catalog,
        PROFILES["stable"],
        users=2,
        rounds=3,
        candidate_pool=6,
        exploration=0.5,
        slate_size=4,
        department="Men",
        storage_root=explicit_store,
    )

    assert explicit_result.interaction_count == 3
    store = RecommenderStorage(
        StorageConfig(directory=explicit_store / "stable" / "user-000")
    )
    stored_interactions = store.list_interactions(user_id="sim-stable-000")
    assert len(stored_interactions) == 3
    slate = store.load_recommendation_slate(stored_interactions[0].recommendation_id)
    assert slate is not None
    assert len(slate.items) == 4
    assert set(stored_interactions[0].displayed_product_ids).issubset(
        {"p00", "p01", "p02", "p03", "p04", "p05"}
    )


def test_run_profile_forwards_exploration_coefficient(
    catalog_dir: Path, tmp_path: Path
) -> None:
    catalog = load_catalog(catalog_dir)
    with_exp_store = tmp_path / "with_exp"
    zero_exp_store = tmp_path / "zero_exp"

    run_profile(
        catalog,
        PROFILES["stable"],
        users=1,
        rounds=1,
        candidate_pool=6,
        exploration=0.5,
        slate_size=4,
        department="Men",
        storage_root=with_exp_store,
    )
    run_profile(
        catalog,
        PROFILES["stable"],
        users=1,
        rounds=1,
        candidate_pool=6,
        exploration=0.0,
        slate_size=4,
        department="Men",
        storage_root=zero_exp_store,
    )

    with_store = RecommenderStorage(
        StorageConfig(directory=with_exp_store / "stable" / "user-000")
    )
    with_interactions = with_store.list_interactions(user_id="sim-stable-000")
    with_slate = with_store.load_recommendation_slate(
        with_interactions[0].recommendation_id
    )
    assert with_slate is not None
    assert with_slate.decisions[0].uncertainty is not None
    assert with_slate.decisions[0].uncertainty > 0.0

    zero_store = RecommenderStorage(
        StorageConfig(directory=zero_exp_store / "stable" / "user-000")
    )
    zero_interactions = zero_store.list_interactions(user_id="sim-stable-000")
    zero_slate = zero_store.load_recommendation_slate(
        zero_interactions[0].recommendation_id
    )
    assert zero_slate is not None
    assert zero_slate.decisions[0].uncertainty == 0.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"users": 1, "rounds": 1, "storage_root": ""}, "storage_root"),
        ({"users": 1, "rounds": 1, "storage_root": "   "}, "storage_root"),
        ({"users": True, "rounds": 1}, "users"),
        ({"users": 1, "rounds": 0}, "rounds"),
    ],
)
def test_run_profile_rejects_invalid_inputs(
    catalog_dir: Path, kwargs: dict[str, object], match: str
) -> None:
    catalog = load_catalog(catalog_dir)

    with pytest.raises(ValueError, match=match):
        run_profile(catalog, PROFILES["stable"], **kwargs)  # type: ignore[arg-type]


def test_run_profile_rejects_path_traversal_profile_name(catalog_dir: Path) -> None:
    catalog = load_catalog(catalog_dir)

    with pytest.raises(ValueError, match="profile.name"):
        run_profile(catalog, PersonaProfile(name="../escape"), users=1, rounds=1)


def test_run_profile_rejects_insufficient_eligible_items() -> None:
    few_women_catalog = ProductCatalog(
        embeddings=EMBEDDINGS[:6],
        product_ids=PRODUCT_IDS[:6],
        metadata_records=[
            {"parent_asin": "p00", "title": "p00", "department": "Men"},
            {"parent_asin": "p01", "title": "p01", "department": "Men"},
            {"parent_asin": "p02", "title": "p02", "department": "Men"},
            {"parent_asin": "p03", "title": "p03", "department": "Men"},
            {"parent_asin": "p04", "title": "p04", "department": "Women"},
            {"parent_asin": "p05", "title": "p05", "department": "Women"},
        ],
    )
    with pytest.raises(ValueError, match="Women"):
        run_profile(
            few_women_catalog,
            PROFILES["diverse"],
            users=1,
            rounds=1,
            department="Women",
        )

    tiny_catalog = ProductCatalog(
        embeddings=EMBEDDINGS[:2],
        product_ids=PRODUCT_IDS[:2],
        metadata_records=[
            {"parent_asin": "p00", "title": "p00"},
            {"parent_asin": "p01", "title": "p01"},
        ],
    )
    with pytest.raises(ValueError, match="catalog"):
        run_profile(tiny_catalog, PROFILES["diverse"], users=1, rounds=1)


def test_run_experiment_runs_selected_profiles(catalog_dir: Path) -> None:
    catalog = load_catalog(catalog_dir)

    results = run_experiment(
        catalog,
        users=1,
        rounds=2,
        profiles={"stable": PROFILES["stable"]},
        candidate_pool=12,
    )

    assert len(results) == 1
    assert results[0].profile == "stable"
    assert results[0].interaction_count == 2
    assert 0.5 < results[0].mean_ndcg <= 1.0
    assert results[0].mean_tau > 0.0
    # Mean is over decision-time rounds, so round 1 (zero preference) lowers it.
    assert results[0].mean_recovery > 0.0
    assert results[0].final_recovery > 0.5


def test_run_experiment_validates_all_profiles_before_writing_storage(
    tmp_path: Path,
) -> None:
    tiny_catalog = ProductCatalog(
        embeddings=EMBEDDINGS[:2],
        product_ids=PRODUCT_IDS[:2],
        metadata_records=[
            {"parent_asin": "p00", "title": "p00"},
            {"parent_asin": "p01", "title": "p01"},
        ],
    )
    store_root = tmp_path / "atomic"

    with pytest.raises(ValueError, match="catalog"):
        run_experiment(
            tiny_catalog,
            users=1,
            rounds=1,
            profiles={"ok": PROFILES["stable"], "too_many": PROFILES["diverse"]},
            storage_root=store_root,
        )

    assert not store_root.exists()


def test_run_experiment_rejects_non_mapping_profiles(catalog_dir: Path) -> None:
    catalog = load_catalog(catalog_dir)

    with pytest.raises(TypeError, match="profiles"):
        run_experiment(catalog, profiles=[PROFILES["stable"]])  # type: ignore[arg-type]


def test_run_experiment_rejects_duplicate_profile_names_with_storage_root(
    catalog_dir: Path, tmp_path: Path
) -> None:
    catalog = load_catalog(catalog_dir)
    store_root = tmp_path / "dup"

    with pytest.raises(ValueError, match="unique"):
        run_experiment(
            catalog,
            users=1,
            rounds=1,
            profiles={"a": PersonaProfile(name="dup"), "b": PersonaProfile(name="dup")},
            storage_root=store_root,
        )

    assert not store_root.exists()


def test_run_experiment_persists_per_profile_storage(
    catalog_dir: Path, tmp_path: Path
) -> None:
    catalog = load_catalog(catalog_dir)
    store_root = tmp_path / "exp"

    results = run_experiment(
        catalog,
        users=1,
        rounds=1,
        profiles={"stable": PROFILES["stable"]},
        candidate_pool=12,
        storage_root=store_root,
    )

    assert len(results) == 1
    assert (store_root / "stable" / "user-000").exists()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"users": 0}, "users"),
        ({"policy": "bad"}, "name"),
        ({"slate_size": 1}, "slate_size"),
        ({"exploration": -1.0}, "exploration"),
    ],
)
def test_run_experiment_rejects_invalid_inputs(
    catalog_dir: Path, kwargs: dict[str, object], match: str
) -> None:
    catalog = load_catalog(catalog_dir)

    with pytest.raises(ValueError, match=match):
        run_experiment(catalog, profiles={}, **kwargs)  # type: ignore[arg-type]


def test_simulate_users_cli_prints_summary_without_output_file(
    catalog_dir: Path,
) -> None:
    from scripts import simulate_users

    result = CliRunner().invoke(
        simulate_users.app,
        [
            str(catalog_dir),
            "--policy",
            "random",
            "--department",
            "Men",
            "--users",
            "2",
            "--rounds",
            "3",
            "--candidate-pool",
            "6",
            "--seed",
            "7",
        ],
    )

    assert result.exit_code == 0, result.output
    assert re.search(r"stable\s+2\s+3\s+", result.stdout)
    assert result.stdout.strip().splitlines()[-1].endswith("3")


def test_simulate_users_cli_forwards_policy_option(catalog_dir: Path) -> None:
    from scripts import simulate_users

    common_args = [
        str(catalog_dir),
        "--department",
        "Men",
        "--users",
        "2",
        "--rounds",
        "3",
        "--candidate-pool",
        "6",
        "--seed",
        "7",
    ]
    rand_result = CliRunner().invoke(
        simulate_users.app, [*common_args, "--policy", "random"]
    )
    greedy_result = CliRunner().invoke(
        simulate_users.app, [*common_args, "--policy", "greedy"]
    )

    assert rand_result.exit_code == 0, rand_result.output
    assert greedy_result.exit_code == 0, greedy_result.output
    assert rand_result.stdout != greedy_result.stdout


def test_simulate_users_cli_rejects_missing_department(catalog_dir: Path) -> None:
    from scripts import simulate_users

    result = CliRunner().invoke(
        simulate_users.app,
        [
            str(catalog_dir),
            "--department",
            "MissingDept",
            "--users",
            "1",
            "--rounds",
            "1",
        ],
    )

    assert result.exit_code != 0


def test_simulate_users_cli_writes_output_and_creates_parent_dirs(
    catalog_dir: Path, tmp_path: Path
) -> None:
    from scripts import simulate_users

    output_path = tmp_path / "nested" / "sim.json"
    result = CliRunner().invoke(
        simulate_users.app,
        [
            str(catalog_dir),
            "--users",
            "1",
            "--rounds",
            "2",
            "--candidate-pool",
            "12",
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "profile" in result.stdout
    assert "stable" in result.stdout
    written = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(written) == 5
    assert written[0]["interaction_count"] == 2


def test_simulate_users_cli_rejects_blank_paths(catalog_dir: Path) -> None:
    from scripts import simulate_users

    blank_catalog = CliRunner().invoke(simulate_users.app, [""])
    blank_output = CliRunner().invoke(
        simulate_users.app, [str(catalog_dir), "--output", ""]
    )

    assert blank_catalog.exit_code != 0
    assert isinstance(blank_catalog.exception, ValueError)
    assert blank_output.exit_code != 0
    assert isinstance(blank_output.exception, ValueError)
