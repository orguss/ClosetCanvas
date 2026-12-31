"""Contract tests for the 1k EmbeddingGemma-2 catalog artifacts.

Skipped when the local data directory is absent (CI does not carry the data).
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

CATALOG_DIR = (
    Path(__file__).resolve().parents[2] / "data/embeddings/embeddinggemma2_1k_v1"
)

REQUIRED_COLUMNS = {
    "parent_asin",
    "embedding_id",
    "title",
    "features_text",
    "clothing_type",
    "image_path",
    "categories",
    "department",
    "main_image_url",
}

pytestmark = pytest.mark.skipif(
    not (CATALOG_DIR / "product_ids.json").exists(),
    reason="1k catalog artifacts not present locally",
)


@pytest.fixture(scope="module")
def product_ids() -> list[str]:
    import json

    return json.loads((CATALOG_DIR / "product_ids.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def catalog() -> pl.DataFrame:
    return pl.read_parquet(CATALOG_DIR / "product_catalog.parquet")


def test_catalog_has_required_columns(catalog: pl.DataFrame) -> None:
    assert set(catalog.columns) >= REQUIRED_COLUMNS


def test_catalog_has_1000_products_with_unique_parent_asin(
    catalog: pl.DataFrame,
) -> None:
    assert catalog.height == 1000
    assert catalog["parent_asin"].n_unique() == 1000


def test_metadata_has_no_nulls_in_key_fields(catalog: pl.DataFrame) -> None:
    for column in ("parent_asin", "embedding_id", "clothing_type", "department"):
        assert catalog[column].null_count() == 0, column


def test_product_ids_are_unique_and_match_catalog(
    product_ids: list[str], catalog: pl.DataFrame
) -> None:
    assert len(product_ids) == len(set(product_ids)) == 1000
    assert set(product_ids) == set(catalog["parent_asin"].to_list())


def test_embedding_id_maps_each_row_to_product_ids(
    product_ids: list[str], catalog: pl.DataFrame
) -> None:
    for row in catalog.select("parent_asin", "embedding_id").iter_rows(named=True):
        assert product_ids[row["embedding_id"]] == row["parent_asin"]


@pytest.mark.parametrize(
    ("filename", "dimension"),
    [("product_embeddings.npy", 768), ("product_embeddings_256.npy", 256)],
)
def test_embedding_matrices_have_expected_shape_and_are_unit_norm(
    filename: str, dimension: int
) -> None:
    matrix = np.load(CATALOG_DIR / filename, mmap_mode="r")

    assert matrix.shape == (1000, dimension)
    assert matrix.dtype == np.float32

    norms = np.linalg.norm(np.asarray(matrix), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_departments_are_balanced(catalog: pl.DataFrame) -> None:
    counts = dict(catalog.group_by("department").len().iter_rows())
    assert counts == {"Men": 500, "Women": 500}
