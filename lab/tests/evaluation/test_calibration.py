"""Tests for fitting simulated-user anchors from interactions."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from closet_lab.evaluation import PROFILES, SyntheticUser, fit_calibration, summarize
from closet_shared.catalog.product_catalog import ProductCatalog

EMBEDDINGS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.1, 1.0, 0.0],
    ],
    dtype=np.float32,
)
PRODUCT_IDS = ["p0", "p1", "p2", "p3"]


@pytest.fixture
def catalog() -> ProductCatalog:
    return ProductCatalog(
        embeddings=EMBEDDINGS,
        product_ids=PRODUCT_IDS,
        metadata_records=[
            {"parent_asin": product_id, "title": product_id}
            for product_id in PRODUCT_IDS
        ],
    )


@pytest.fixture
def catalog_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "catalog"
    directory.mkdir()
    pl.DataFrame(
        [
            {"parent_asin": "p0", "title": "p0"},
            {"parent_asin": "p1", "title": "p1"},
            {"parent_asin": "p2", "title": "p2"},
            {"parent_asin": "p3", "title": "p3"},
        ]
    ).write_parquet(directory / "product_catalog.parquet")
    (directory / "product_ids.json").write_text(
        json.dumps(PRODUCT_IDS), encoding="utf-8"
    )
    np.save(directory / "product_embeddings.npy", EMBEDDINGS)
    return directory


@pytest.fixture
def interactions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2", "u2", "u2", "u3", "u3", "u3", "u3"],
            "parent_asin": ["p0", "p1", "p2", "p0", "p1", "p2", "p0", "p1", "p2", "p3"],
            "timestamp": [1, 2, 3, 1, 2, 3, 1, 2, 3, 4],
            "rating": [5.0, 4.0, 5.0, 1.0, 2.0, 1.0, 5.0, 4.0, 5.0, 5.0],
        }
    )


def test_fit_skips_users_without_positive_ratings(
    catalog: ProductCatalog, interactions: pl.DataFrame
) -> None:
    calibration = fit_calibration(catalog, interactions, center=False)

    assert [user.user_id for user in calibration.users] == ["u1", "u3"]
    assert [user.items for user in calibration.users] == [3, 4]


def test_fit_anchor_points_at_the_liked_items(
    catalog: ProductCatalog, interactions: pl.DataFrame
) -> None:
    calibration = fit_calibration(catalog, interactions, center=False)

    anchor = np.array(calibration.users[0].anchor)
    assert anchor[0] > 0.5
    assert anchor[2] == pytest.approx(0.0)
    assert calibration.users[0].concentration > 0.7


def test_stability_needs_four_items(
    catalog: ProductCatalog, interactions: pl.DataFrame
) -> None:
    calibration = fit_calibration(catalog, interactions, center=False)

    assert calibration.users[0].stability is None
    assert calibration.users[1].stability == pytest.approx(0.027330418, abs=1e-6)


def test_centering_sets_a_nonzero_offset(
    catalog: ProductCatalog, interactions: pl.DataFrame
) -> None:
    raw = fit_calibration(catalog, interactions, center=False)
    centered = fit_calibration(catalog, interactions, center=True)

    assert np.linalg.norm(raw.offset) == 0.0
    assert np.linalg.norm(centered.offset) > 0.0
    assert centered.users[0].concentration == pytest.approx(0.44227769, abs=1e-6)
    assert raw.users[0].concentration == pytest.approx(0.73259159, abs=1e-6)
    assert summarize(centered) == {
        "users": 2,
        "items_median": 3.5,
        "concentration_median": pytest.approx(0.24292229, abs=1e-6),
        "concentration_p10": pytest.approx(0.08343797, abs=1e-6),
        "concentration_p90": pytest.approx(0.40240661, abs=1e-6),
        "stability_median": pytest.approx(-0.99988232, abs=1e-6),
        "stability_p10": pytest.approx(-0.99988232, abs=1e-6),
        "stability_p90": pytest.approx(-0.99988232, abs=1e-6),
        "stability_users": 1,
    }


def test_summarize_empty_calibration_returns_consistent_schema(
    catalog: ProductCatalog,
) -> None:
    empty = pl.DataFrame(
        schema={
            "user_id": pl.String,
            "parent_asin": pl.String,
            "timestamp": pl.Int64,
            "rating": pl.Float64,
        }
    )

    calibration = fit_calibration(catalog, empty)

    assert summarize(calibration) == {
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


def test_fit_calibration_rejects_missing_columns(catalog: ProductCatalog) -> None:
    with pytest.raises(ValueError, match="missing columns"):
        fit_calibration(catalog, pl.DataFrame({"user_id": ["u1"]}))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"min_items": 0}, "min_items"),
        ({"min_items": True}, "min_items"),
        ({"min_rating": float("nan")}, "min_rating"),
        ({"center": "yes"}, "center"),
    ],
)
def test_fit_calibration_rejects_invalid_parameters(
    catalog: ProductCatalog,
    interactions: pl.DataFrame,
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        fit_calibration(catalog, interactions, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("ratings", [[True, True, True], ["bad", "bad", "bad"]])
def test_fit_calibration_rejects_non_numeric_rating_column(
    catalog: ProductCatalog, ratings: list[object]
) -> None:
    bad_ratings = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "parent_asin": ["p0", "p1", "p2"],
            "timestamp": [1, 2, 3],
            "rating": ratings,
        }
    )

    with pytest.raises(ValueError, match="rating"):
        fit_calibration(catalog, bad_ratings)


def test_fit_calibration_filters_nulls_and_deduplicates_items(
    catalog: ProductCatalog,
) -> None:
    dirty = pl.DataFrame(
        {
            "user_id": [
                None,
                "",
                "",
                "   ",
                "   ",
                "u4",
                "u4",
                "u4",
                "u4",
                "u4",
                "u4",
            ],
            "parent_asin": [
                "p0",
                "p0",
                "p1",
                "p0",
                "p1",
                "p0",
                "missing",
                "p0",
                "p0",
                "p1",
                "p2",
            ],
            "timestamp": [1, 1, 2, 1, 2, None, 2, 3, 4, 5, 6],
            "rating": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 4.0, 5.0, 5.0],
        }
    )

    calibration = fit_calibration(catalog, dirty, min_items=2, center=False)

    assert len(calibration.users) == 1
    assert calibration.users[0].user_id == "u4"
    assert calibration.users[0].items == 3


def test_fit_calibration_skips_zero_norm_anchor_history() -> None:
    canceling_catalog = ProductCatalog(
        embeddings=np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32),
        product_ids=["a", "b"],
        metadata_records=[
            {"parent_asin": "a", "title": "a"},
            {"parent_asin": "b", "title": "b"},
        ],
    )
    frame = pl.DataFrame(
        {
            "user_id": ["u0", "u0"],
            "parent_asin": ["a", "b"],
            "timestamp": [1, 2],
            "rating": [5.0, 5.0],
        }
    )

    calibration = fit_calibration(canceling_catalog, frame, min_items=2, center=False)

    assert calibration.users == ()


def test_fit_calibration_centers_normalized_embeddings_and_connects_to_synthetic_user(
    catalog: ProductCatalog, interactions: pl.DataFrame
) -> None:
    scaled_embeddings = EMBEDDINGS.copy()
    scaled_embeddings[1] = scaled_embeddings[1] * 100.0
    scaled_catalog = ProductCatalog(
        embeddings=scaled_embeddings,
        product_ids=PRODUCT_IDS,
        metadata_records=[
            {"parent_asin": product_id, "title": product_id}
            for product_id in PRODUCT_IDS
        ],
    )

    unit_cal = fit_calibration(catalog, interactions, center=True)
    scaled_cal = fit_calibration(scaled_catalog, interactions, center=True)
    assert np.allclose(scaled_cal.offset, unit_cal.offset)

    user = SyntheticUser(
        user_id="fit-u1",
        anchors=np.array([unit_cal.users[0].anchor]),
        profile=PROFILES["stable"],
        seed=1,
        offset=unit_cal.offset,
    )
    utilities = user.utilities(catalog.embeddings[[0, 2]])
    assert utilities[0] > utilities[1]


def test_fit_calibration_drops_superseded_positive_ratings_and_nonfinite_ratings(
    catalog: ProductCatalog,
) -> None:
    mixed = pl.DataFrame(
        {
            "user_id": [
                "u_flip",
                "u_flip",
                "u_flip",
                "u_flip",
                "u_inf",
                "u_inf",
                "u_inf",
                "u_inf",
            ],
            "parent_asin": ["p0", "p0", "p1", "p2", "p0", "p1", "p2", "p3"],
            "timestamp": [1, 2, 3, 4, 1, 2, 3, 4],
            "rating": [5.0, 1.0, 5.0, 5.0, float("inf"), 5.0, 5.0, 5.0],
        }
    )

    calibration = fit_calibration(catalog, mixed, min_items=3, center=False)

    assert [user.user_id for user in calibration.users] == ["u_inf"]
    assert calibration.users[0].items == 3
    assert np.isfinite(calibration.users[0].anchor).all()
    assert np.isfinite(calibration.users[0].concentration)


def test_fit_calibration_sorts_out_of_order_timestamps_before_dedup_and_stability(
    catalog: ProductCatalog,
) -> None:
    unsorted = pl.DataFrame(
        {
            "user_id": ["u3", "u3", "u3", "u3", "u3"],
            "parent_asin": ["p2", "p0", "p3", "p1", "p1"],
            "timestamp": [3, 1, 4, 2, 1],
            "rating": [5.0, 5.0, 5.0, 4.0, 1.0],
        }
    )

    calibration = fit_calibration(catalog, unsorted, min_items=3, center=False)

    assert len(calibration.users) == 1
    assert calibration.users[0].items == 4
    assert calibration.users[0].stability == pytest.approx(0.027330418, abs=1e-6)


def test_fit_calibration_rejects_nested_column_dtypes(
    catalog: ProductCatalog,
) -> None:
    nested = pl.DataFrame(
        {
            "user_id": [["u1"], ["u1"], ["u1"]],
            "parent_asin": ["p0", "p1", "p2"],
            "timestamp": [1, 2, 3],
            "rating": [5.0, 5.0, 5.0],
        }
    )

    with pytest.raises(ValueError, match="scalar"):
        fit_calibration(catalog, nested)


def test_fit_calibration_returns_none_stability_when_half_history_cancels() -> None:
    half_cancel_catalog = ProductCatalog(
        embeddings=np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, 0.9]], dtype=np.float32
        ),
        product_ids=["p0", "p1", "p2", "p3"],
        metadata_records=[
            {"parent_asin": "p0", "title": "p0"},
            {"parent_asin": "p1", "title": "p1"},
            {"parent_asin": "p2", "title": "p2"},
            {"parent_asin": "p3", "title": "p3"},
        ],
    )
    frame = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u1"],
            "parent_asin": ["p0", "p1", "p2", "p3"],
            "timestamp": [1, 2, 3, 4],
            "rating": [5.0, 5.0, 5.0, 5.0],
        }
    )

    calibration = fit_calibration(half_cancel_catalog, frame, center=False)

    assert len(calibration.users) == 1
    assert calibration.users[0].items == 4
    assert calibration.users[0].anchor == pytest.approx((0.0, 1.0))
    assert calibration.users[0].stability is None


def test_fit_calibration_handles_all_null_rating_column(
    catalog: ProductCatalog,
) -> None:
    all_null = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "parent_asin": ["p0", "p1", "p2"],
            "timestamp": [1, 2, 3],
            "rating": [None, None, None],
        }
    )

    calibration = fit_calibration(catalog, all_null)

    assert calibration.users == ()


def test_fit_calibration_accepts_integer_ratings_and_handles_no_stability_users(
    catalog: ProductCatalog,
) -> None:
    integer_ratings = pl.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "parent_asin": ["p0", "p1", "p2"],
            "timestamp": [1, 2, 3],
            "rating": [5, 4, 5],
        }
    )

    calibration = fit_calibration(catalog, integer_ratings, min_items=3, center=False)

    assert len(calibration.users) == 1
    assert calibration.users[0].items == 3
    assert summarize(calibration) == {
        "users": 1,
        "items_median": 3.0,
        "concentration_median": pytest.approx(0.73259159, abs=1e-6),
        "concentration_p10": pytest.approx(0.73259159, abs=1e-6),
        "concentration_p90": pytest.approx(0.73259159, abs=1e-6),
        "stability_median": None,
        "stability_p10": None,
        "stability_p90": None,
        "stability_users": 0,
    }


def test_fit_personas_cli_runs_without_output_file(
    catalog_dir: Path, interactions: pl.DataFrame, tmp_path: Path
) -> None:
    from closet_lab.scripts import fit_personas

    interactions_path = tmp_path / "interactions.parquet"
    interactions.write_parquet(interactions_path)

    result = CliRunner().invoke(
        fit_personas.app,
        [str(catalog_dir), str(interactions_path), "--no-center"],
    )

    assert result.exit_code == 0, result.output
    printed = json.loads(result.stdout)
    assert printed["centered"] is False
    assert printed["users"] == 2


def test_fit_personas_cli_forwards_min_rating_and_writes_nested_output(
    catalog_dir: Path, interactions: pl.DataFrame, tmp_path: Path
) -> None:
    from closet_lab.scripts import fit_personas

    expanded = pl.concat(
        [
            interactions,
            pl.DataFrame(
                {
                    "user_id": ["u_mid", "u_mid", "u_mid"],
                    "parent_asin": ["p0", "p1", "p2"],
                    "timestamp": [1, 2, 3],
                    "rating": [3.5, 3.5, 3.5],
                }
            ),
        ]
    )
    interactions_path = tmp_path / "interactions.parquet"
    expanded.write_parquet(interactions_path)
    output_path = tmp_path / "nested" / "fit.json"

    result = CliRunner().invoke(
        fit_personas.app,
        [
            str(catalog_dir),
            str(interactions_path),
            "--min-rating",
            "3.5",
            "--min-items",
            "3",
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    printed = json.loads(result.stdout)
    assert printed["users"] == 3
    assert printed["min_rating"] == 3.5
    assert "concentration_p90" in printed
    written = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(written["offset"]) == 4
    assert len(written["users"]) == 3


def test_fit_personas_cli_forwards_min_items(
    catalog_dir: Path, interactions: pl.DataFrame, tmp_path: Path
) -> None:
    from closet_lab.scripts import fit_personas

    interactions_path = tmp_path / "interactions.parquet"
    interactions.write_parquet(interactions_path)

    result = CliRunner().invoke(
        fit_personas.app,
        [str(catalog_dir), str(interactions_path), "--min-items", "4"],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["users"] == 1


def test_fit_personas_cli_forwards_embeddings_option(
    catalog_dir: Path, interactions: pl.DataFrame, tmp_path: Path
) -> None:
    from closet_lab.scripts import fit_personas

    np.save(
        catalog_dir / "embeddings_2d.npy",
        np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 1.0]], dtype=np.float32),
    )
    interactions_path = tmp_path / "interactions.parquet"
    interactions.write_parquet(interactions_path)
    output_path = tmp_path / "fit_2d.json"

    result = CliRunner().invoke(
        fit_personas.app,
        [
            str(catalog_dir),
            str(interactions_path),
            "--embeddings",
            "embeddings_2d.npy",
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    written = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(written["offset"]) == 2


def test_fit_personas_cli_rejects_blank_paths(
    catalog_dir: Path, interactions: pl.DataFrame, tmp_path: Path
) -> None:
    from closet_lab.scripts import fit_personas

    interactions_path = tmp_path / "interactions.parquet"
    interactions.write_parquet(interactions_path)

    blank_catalog = CliRunner().invoke(fit_personas.app, ["", str(interactions_path)])
    blank_interactions = CliRunner().invoke(fit_personas.app, [str(catalog_dir), ""])

    assert blank_catalog.exit_code != 0
    assert isinstance(blank_catalog.exception, ValueError)
    assert blank_interactions.exit_code != 0
    assert isinstance(blank_interactions.exception, ValueError)


def test_fit_personas_cli_rejects_blank_output(
    catalog_dir: Path, interactions: pl.DataFrame, tmp_path: Path
) -> None:
    from closet_lab.scripts import fit_personas

    interactions_path = tmp_path / "interactions.parquet"
    interactions.write_parquet(interactions_path)

    result = CliRunner().invoke(
        fit_personas.app,
        [str(catalog_dir), str(interactions_path), "--output", ""],
    )

    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
