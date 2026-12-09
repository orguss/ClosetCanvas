"""Tests for product catalog functionality."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from closet_canvas.rl_recommender.catalog import ProductCatalog
from closet_canvas.rl_recommender.config import CatalogConfig
from closet_canvas.rl_recommender.types import Product

# ---------------------------------------------------------------------------
# Initialization and catalog structure
# ---------------------------------------------------------------------------


def test_catalog_initializes_successfully(catalog: ProductCatalog) -> None:
    """The catalog should initialize with valid input data."""
    assert len(catalog) == 4
    assert catalog.product_ids == (
        "B000000001",
        "B000000002",
        "B000000003",
        "B000000004",
    )


def test_catalog_maps_product_ids_to_embedding_rows(
    catalog: ProductCatalog,
) -> None:
    """Product IDs should map to their original embedding row indices."""
    assert catalog.get_embedding_index("B000000001") == 0
    assert catalog.get_embedding_index("B000000002") == 1
    assert catalog.get_embedding_index("B000000003") == 2
    assert catalog.get_embedding_index("B000000004") == 3


def test_catalog_maps_embedding_rows_to_product_ids(
    catalog: ProductCatalog,
) -> None:
    """Embedding row indices should map back to the correct product IDs."""
    assert catalog.get_product_id(0) == "B000000001"
    assert catalog.get_product_id(1) == "B000000002"
    assert catalog.get_product_id(2) == "B000000003"
    assert catalog.get_product_id(3) == "B000000004"


def test_catalog_contains_product(catalog: ProductCatalog) -> None:
    """Membership checks should identify products in the catalog."""
    assert "B000000001" in catalog
    assert "UNKNOWN" not in catalog


def test_get_product_returns_product_instance(
    catalog: ProductCatalog,
) -> None:
    """Product lookup should return a validated Product instance."""
    product = catalog.get_product("B000000001")

    assert isinstance(product, Product)
    assert product.product_id == "B000000001"
    assert product.embedding_index == 0
    assert product.metadata["title"] == "Men's black shirt"


def test_get_metadata_returns_product_metadata(
    catalog: ProductCatalog,
) -> None:
    """Metadata lookup should return the requested product metadata."""
    metadata = catalog.get_metadata("B000000002")

    assert metadata["parent_asin"] == "B000000002"
    assert metadata["title"] == "Women's blue shirt"


def test_get_metadata_returns_independent_top_level_mapping(
    catalog: ProductCatalog,
) -> None:
    """Changing the returned mapping should not replace stored metadata."""
    metadata = catalog.get_metadata("B000000001")
    metadata["title"] = "Changed title"

    assert catalog.get_metadata("B000000001")["title"] == "Men's black shirt"


def test_unknown_product_lookup_raises_key_error(
    catalog: ProductCatalog,
) -> None:
    """Unknown product IDs should raise KeyError."""
    with pytest.raises(KeyError, match="does not exist"):
        catalog.get_product("UNKNOWN")


def test_embedding_index_rejects_non_string_product_id(
    catalog: ProductCatalog,
) -> None:
    """Product ID lookup should reject values that are not strings."""
    with pytest.raises(TypeError, match="must be a string"):
        catalog.get_embedding_index(123)  # type: ignore[arg-type]


def test_product_id_lookup_rejects_negative_index(
    catalog: ProductCatalog,
) -> None:
    """Negative embedding indices should raise IndexError."""
    with pytest.raises(IndexError):
        catalog.get_product_id(-1)


def test_product_id_lookup_rejects_out_of_range_index(
    catalog: ProductCatalog,
) -> None:
    """Indices beyond the embedding matrix should raise IndexError."""
    with pytest.raises(IndexError):
        catalog.get_product_id(4)


def test_product_id_lookup_rejects_boolean_index(
    catalog: ProductCatalog,
) -> None:
    """Boolean values should not be accepted as embedding indices."""
    with pytest.raises(TypeError):
        catalog.get_product_id(True)


# ---------------------------------------------------------------------------
# Product ID validation
# ---------------------------------------------------------------------------


def test_product_ids_must_not_be_empty() -> None:
    """An empty product ID collection should be rejected."""
    with pytest.raises(ValueError, match="cannot be empty"):
        ProductCatalog.validate_product_ids([])


def test_product_ids_must_be_unique() -> None:
    """Duplicate product IDs should be rejected."""
    with pytest.raises(ValueError, match="must be unique"):
        ProductCatalog.validate_product_ids(["A", "A"])


def test_product_ids_must_be_strings() -> None:
    """Non-string product IDs should be rejected."""
    with pytest.raises(TypeError, match="must be a string"):
        ProductCatalog.validate_product_ids(["A", 123])  # type: ignore[list-item]


def test_product_ids_must_not_be_blank() -> None:
    """Blank product IDs should be rejected."""
    with pytest.raises(ValueError, match="cannot be empty"):
        ProductCatalog.validate_product_ids(["A", "  "])


def test_product_ids_cannot_be_passed_as_a_single_string() -> None:
    """A single string should not be interpreted as an ID collection."""
    with pytest.raises(TypeError):
        ProductCatalog.validate_product_ids("B000000001")


# ---------------------------------------------------------------------------
# Metadata validation
# ---------------------------------------------------------------------------


def test_catalog_rejects_duplicate_metadata_records(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Duplicate metadata records should be rejected."""
    duplicated_records = metadata_records + [metadata_records[0]]

    with pytest.raises(ValueError, match="Duplicate metadata"):
        ProductCatalog(
            embeddings=embeddings,
            product_ids=product_ids,
            metadata_records=duplicated_records,
        )


def test_catalog_rejects_missing_metadata(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Every embedding product must have a metadata record."""
    incomplete_records = metadata_records[:-1]

    with pytest.raises(ValueError, match="do not match"):
        ProductCatalog(
            embeddings=embeddings,
            product_ids=product_ids,
            metadata_records=incomplete_records,
        )


def test_catalog_rejects_unexpected_metadata(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Metadata must not contain products absent from the embedding IDs."""
    unexpected_records = metadata_records + [
        {
            "parent_asin": "UNKNOWN",
            "title": "Unknown product",
        }
    ]

    with pytest.raises(ValueError, match="do not match"):
        ProductCatalog(
            embeddings=embeddings,
            product_ids=product_ids,
            metadata_records=unexpected_records,
        )


def test_catalog_rejects_metadata_without_parent_asin(
    embeddings: np.ndarray,
    product_ids: list[str],
) -> None:
    """Every metadata record must contain parent_asin."""
    records = [
        {
            "title": "Product without an ID",
        }
    ]

    with pytest.raises(ValueError, match="parent_asin"):
        ProductCatalog(
            embeddings=embeddings[:1],
            product_ids=product_ids[:1],
            metadata_records=records,
        )


def test_catalog_rejects_blank_parent_asin(
    embeddings: np.ndarray,
    product_ids: list[str],
) -> None:
    """Metadata parent_asin values cannot be blank."""
    records = [
        {
            "parent_asin": " ",
            "title": "Invalid product",
        }
    ]

    with pytest.raises(ValueError, match="parent_asin"):
        ProductCatalog(
            embeddings=embeddings[:1],
            product_ids=product_ids[:1],
            metadata_records=records,
        )


def test_catalog_rejects_non_mapping_metadata_record(
    embeddings: np.ndarray,
    product_ids: list[str],
) -> None:
    """Metadata records must be mappings."""
    with pytest.raises(TypeError, match="must be a mapping"):
        ProductCatalog(
            embeddings=embeddings[:1],
            product_ids=product_ids[:1],
            metadata_records=["invalid"],  # type: ignore[list-item]
        )


# ---------------------------------------------------------------------------
# Embedding validation and normalization
# ---------------------------------------------------------------------------


def test_catalog_rejects_one_dimensional_embeddings(
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """The embedding matrix must have two dimensions."""
    with pytest.raises(ValueError, match="two-dimensional"):
        ProductCatalog(
            embeddings=np.array([1.0, 2.0, 3.0, 4.0]),
            product_ids=product_ids[:1],
            metadata_records=metadata_records[:1],
        )


def test_catalog_rejects_empty_embedding_matrix(
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """The embedding matrix cannot have zero rows."""
    with pytest.raises(ValueError, match="cannot be empty"):
        ProductCatalog(
            embeddings=np.empty((0, 4), dtype=np.float32),
            product_ids=product_ids[:1],
            metadata_records=metadata_records[:1],
        )


def test_catalog_rejects_zero_embedding_dimension(
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Embedding vectors must contain at least one dimension."""
    with pytest.raises(ValueError, match="zero dimensions"):
        ProductCatalog(
            embeddings=np.empty((1, 0), dtype=np.float32),
            product_ids=product_ids[:1],
            metadata_records=metadata_records[:1],
        )


def test_catalog_rejects_embedding_row_count_mismatch(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Embedding rows must match the number of product IDs."""
    with pytest.raises(ValueError, match="number of embedding rows"):
        ProductCatalog(
            embeddings=embeddings[:-1],
            product_ids=product_ids,
            metadata_records=metadata_records,
        )


def test_catalog_rejects_non_numeric_embeddings(
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Embedding matrices must contain numeric values."""
    with pytest.raises(TypeError, match="numeric values"):
        ProductCatalog(
            embeddings=np.array([["a", "b"]]),
            product_ids=product_ids[:1],
            metadata_records=metadata_records[:1],
        )


def test_catalog_rejects_complex_embeddings(
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Complex-valued embeddings are not supported."""
    with pytest.raises(TypeError, match="Complex-valued"):
        ProductCatalog(
            embeddings=np.array([[1.0 + 1.0j, 2.0 + 0.0j]]),
            product_ids=product_ids[:1],
            metadata_records=metadata_records[:1],
        )


def test_catalog_rejects_non_finite_embeddings(
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Embedding vectors cannot contain NaN or infinity."""
    invalid_embeddings = np.array([[1.0, np.nan, 0.0, 0.0]])

    with pytest.raises(ValueError, match="finite values"):
        ProductCatalog(
            embeddings=invalid_embeddings,
            product_ids=product_ids[:1],
            metadata_records=metadata_records[:1],
        )


def test_catalog_rejects_zero_norm_embeddings(
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Embedding vectors cannot have zero norm."""
    invalid_embeddings = np.zeros((1, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="zero norm"):
        ProductCatalog(
            embeddings=invalid_embeddings,
            product_ids=product_ids[:1],
            metadata_records=metadata_records[:1],
        )


def test_catalog_rejects_wrong_configured_embedding_dimension(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Embedding dimensions must match CatalogConfig when specified."""
    config = CatalogConfig(embedding_dimension=8)

    with pytest.raises(ValueError, match="Embedding dimension"):
        ProductCatalog(
            embeddings=embeddings,
            product_ids=product_ids,
            metadata_records=metadata_records,
            config=config,
        )


def test_catalog_normalizes_embeddings_by_default(
    catalog: ProductCatalog,
) -> None:
    """Retrieved embedding vectors should have unit norm by default."""
    embeddings = catalog.get_embeddings(catalog.product_ids)

    norms = np.linalg.norm(embeddings, axis=1)

    np.testing.assert_allclose(
        norms,
        np.ones(len(catalog.product_ids)),
        rtol=1e-6,
        atol=1e-6,
    )


def test_catalog_can_disable_embedding_normalization(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """The configuration should control stored embedding normalization."""
    config = CatalogConfig(normalize_embeddings=False)

    catalog = ProductCatalog(
        embeddings=embeddings,
        product_ids=product_ids,
        metadata_records=metadata_records,
        config=config,
    )

    np.testing.assert_array_equal(catalog.embeddings, embeddings)


def test_normalize_embedding_matrix_returns_unit_vectors() -> None:
    """The normalization helper should produce unit-length rows."""
    embeddings = np.array(
        [
            [3.0, 4.0],
            [5.0, 12.0],
        ],
        dtype=np.float32,
    )

    normalized = ProductCatalog.normalize_embedding_matrix(embeddings)

    norms = np.linalg.norm(normalized, axis=1)

    np.testing.assert_allclose(
        norms,
        np.ones(2),
        rtol=1e-6,
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# Embedding access
# ---------------------------------------------------------------------------


def test_get_embedding_returns_correct_vector(
    catalog: ProductCatalog,
    embeddings: np.ndarray,
) -> None:
    """Embedding lookup should return the vector for the requested product."""
    actual = catalog.get_embedding("B000000003")

    np.testing.assert_allclose(
        actual,
        embeddings[2],
        rtol=1e-6,
        atol=1e-6,
    )


def test_get_embeddings_preserves_requested_order(
    catalog: ProductCatalog,
    embeddings: np.ndarray,
) -> None:
    """Batch embedding lookup should preserve the requested ID order."""
    actual = catalog.get_embeddings(["B000000003", "B000000001"])

    expected = np.stack([embeddings[2], embeddings[0]])

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-6,
        atol=1e-6,
    )


def test_get_embeddings_returns_correct_empty_shape(
    catalog: ProductCatalog,
) -> None:
    """An empty ID collection should return an empty embedding matrix."""
    actual = catalog.get_embeddings([])

    assert actual.shape == (0, 4)
    assert actual.dtype == np.float32


def test_get_embeddings_rejects_unknown_product(
    catalog: ProductCatalog,
) -> None:
    """Batch embedding lookup should reject unknown product IDs."""
    with pytest.raises(KeyError, match="does not exist"):
        catalog.get_embeddings(["UNKNOWN"])


# ---------------------------------------------------------------------------
# Candidate retrieval
# ---------------------------------------------------------------------------


def test_get_candidates_returns_all_products(
    catalog: ProductCatalog,
) -> None:
    """Candidate retrieval without filters should return the full catalog."""
    assert catalog.get_candidates() == catalog.product_ids


def test_get_candidates_filters_by_department(
    catalog: ProductCatalog,
) -> None:
    """Department filtering should return matching products only."""
    candidates = catalog.get_candidates(department="Men")

    assert candidates == ("B000000001", "B000000003")


def test_get_candidates_filters_explicit_product_ids(
    catalog: ProductCatalog,
) -> None:
    """Explicit candidate IDs should restrict the candidate set."""
    candidates = catalog.get_candidates(product_ids=["B000000004", "B000000001"])

    assert candidates == ("B000000001", "B000000004")


def test_get_candidates_preserves_catalog_order(
    catalog: ProductCatalog,
) -> None:
    """Candidate results should follow the catalog's stable order."""
    candidates = catalog.get_candidates(product_ids=["B000000004", "B000000002"])

    assert candidates == ("B000000002", "B000000004")


def test_get_candidates_returns_empty_for_empty_input(
    catalog: ProductCatalog,
) -> None:
    """An explicitly empty candidate list should return no candidates."""
    assert catalog.get_candidates(product_ids=[]) == ()


def test_get_candidates_rejects_unknown_product_ids(
    catalog: ProductCatalog,
) -> None:
    """Unknown explicit candidate IDs should raise KeyError."""
    with pytest.raises(KeyError, match="Unknown candidate"):
        catalog.get_candidates(product_ids=["UNKNOWN"])


def test_get_candidates_rejects_duplicate_product_ids(
    catalog: ProductCatalog,
) -> None:
    """Duplicate explicit candidate IDs should be rejected."""
    with pytest.raises(ValueError, match="must be unique"):
        catalog.get_candidates(product_ids=["B000000001", "B000000001"])


def test_get_candidates_rejects_invalid_department(
    catalog: ProductCatalog,
) -> None:
    """Department filters must be non-empty strings."""
    with pytest.raises(ValueError, match="Department"):
        catalog.get_candidates(department=" ")


def test_get_candidates_combines_id_and_department_filters(
    catalog: ProductCatalog,
) -> None:
    """Explicit IDs and department filters should apply together."""
    candidates = catalog.get_candidates(
        product_ids=[
            "B000000001",
            "B000000002",
            "B000000003",
        ],
        department="Men",
    )

    assert candidates == ("B000000001", "B000000003")


# ---------------------------------------------------------------------------
# Image references
# ---------------------------------------------------------------------------


def test_extract_image_urls_prefers_high_resolution_images() -> None:
    """Image URL extraction should prioritize hi_res over other variants."""
    images = {
        "hi_res": "https://example.com/high.jpg",
        "large": "https://example.com/large.jpg",
        "thumb": "https://example.com/thumb.jpg",
    }

    result = ProductCatalog.extract_image_urls(images)

    assert result == (
        "https://example.com/high.jpg",
        "https://example.com/large.jpg",
        "https://example.com/thumb.jpg",
    )


def test_extract_image_urls_supports_list_of_image_records() -> None:
    """Image extraction should support Amazon-style image record lists."""
    images = [
        {
            "hi_res": "https://example.com/high.jpg",
            "large": "https://example.com/large.jpg",
        },
        {
            "hi_res": "https://example.com/high-2.jpg",
        },
    ]

    result = ProductCatalog.extract_image_urls(images)

    assert result == (
        "https://example.com/high.jpg",
        "https://example.com/high-2.jpg",
        "https://example.com/large.jpg",
    )


def test_extract_image_urls_removes_duplicates() -> None:
    """Duplicate image URLs should appear only once."""
    images = {
        "hi_res": "https://example.com/image.jpg",
        "large": "https://example.com/image.jpg",
    }

    assert ProductCatalog.extract_image_urls(images) == (
        "https://example.com/image.jpg",
    )


def test_extract_image_urls_rejects_non_http_urls() -> None:
    """Image extraction should ignore non-HTTP URL schemes."""
    images = {
        "hi_res": "file:///tmp/image.jpg",
        "large": "https://example.com/image.jpg",
    }

    assert ProductCatalog.extract_image_urls(images) == (
        "https://example.com/image.jpg",
    )


def test_extract_image_urls_handles_missing_images() -> None:
    """Missing image metadata should return an empty tuple."""
    assert ProductCatalog.extract_image_urls(None) == ()


def test_get_image_reference_returns_high_resolution_url(
    catalog: ProductCatalog,
) -> None:
    """Image lookup should return the highest-priority available URL."""
    image_reference = catalog.get_image_reference("B000000001")

    assert image_reference == "https://example.com/black-shirt-hi.jpg"


def test_get_image_reference_returns_none_without_images(
    catalog: ProductCatalog,
) -> None:
    """Products without image metadata should return None."""
    assert catalog.get_image_reference("B000000003") is None


def test_get_image_reference_prefers_local_image(
    catalog: ProductCatalog,
    tmp_path: Path,
) -> None:
    """An existing local image should take priority over remote URLs."""
    image_directory = tmp_path / "images"
    image_directory.mkdir()

    local_image = image_directory / "B000000001.jpg"
    local_image.write_bytes(b"test image")

    result = catalog.get_image_reference(
        "B000000001",
        image_directory=image_directory,
    )

    assert result == local_image


def test_get_image_reference_falls_back_to_main_image_url() -> None:
    """Image lookup should fall back to main_image_url when images is absent."""
    catalog = ProductCatalog(
        embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
        product_ids=["B000000010"],
        metadata_records=[
            {
                "parent_asin": "B000000010",
                "main_image_url": "https://example.com/main.jpg",
            }
        ],
    )

    assert catalog.get_image_reference("B000000010") == "https://example.com/main.jpg"


def test_get_image_reference_ignores_invalid_main_image_url() -> None:
    """Non-HTTP or blank main_image_url values should be ignored."""
    catalog = ProductCatalog(
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        product_ids=["B000000011", "B000000012"],
        metadata_records=[
            {
                "parent_asin": "B000000011",
                "main_image_url": "ftp://example.com/bad.jpg",
            },
            {
                "parent_asin": "B000000012",
                "main_image_url": "   ",
            },
        ],
    )

    assert catalog.get_image_reference("B000000011") is None
    assert catalog.get_image_reference("B000000012") is None


# ---------------------------------------------------------------------------
# Similarity calculations
# ---------------------------------------------------------------------------


def test_calculate_similarity_returns_cosine_similarity(
    catalog: ProductCatalog,
) -> None:
    """Similarity calculations should return cosine similarity values."""
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    similarities = catalog.calculate_similarity(
        query_embedding=query,
        product_ids=["B000000001", "B000000002", "B000000003"],
    )

    np.testing.assert_allclose(
        similarities,
        np.array([1.0, 0.9938837, 0.0], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


def test_calculate_similarity_is_cosine_when_normalization_disabled(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> None:
    """Cosine similarity should remain correct without stored normalization."""
    scaled_embeddings = embeddings * 5.0
    config = CatalogConfig(normalize_embeddings=False)

    catalog = ProductCatalog(
        embeddings=scaled_embeddings,
        product_ids=product_ids,
        metadata_records=metadata_records,
        config=config,
    )

    query = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)

    similarities = catalog.calculate_similarity(
        query_embedding=query,
        product_ids=["B000000001", "B000000002"],
    )

    np.testing.assert_allclose(
        similarities,
        np.array([1.0, 0.9938837], dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


def test_calculate_similarity_returns_empty_array_for_no_candidates(
    catalog: ProductCatalog,
) -> None:
    """Similarity calculation should handle an empty candidate collection."""
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    similarities = catalog.calculate_similarity(query, [])

    assert similarities.shape == (0,)
    assert similarities.dtype == np.float32


def test_calculate_similarity_rejects_wrong_query_dimension(
    catalog: ProductCatalog,
) -> None:
    """Query and catalog embedding dimensions must match."""
    query = np.array([1.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError, match="dimension"):
        catalog.calculate_similarity(query, ["B000000001"])


def test_calculate_similarity_rejects_zero_query_embedding(
    catalog: ProductCatalog,
) -> None:
    """A zero query vector cannot be used for cosine similarity."""
    query = np.zeros(4, dtype=np.float32)

    with pytest.raises(ValueError, match="zero norm"):
        catalog.calculate_similarity(query, ["B000000001"])


def test_calculate_similarity_rejects_non_finite_query_embedding(
    catalog: ProductCatalog,
) -> None:
    """Query embeddings must contain finite values."""
    query = np.array([1.0, np.nan, 0.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError, match="finite values"):
        catalog.calculate_similarity(query, ["B000000001"])


def test_find_similar_products_returns_ranked_results(
    catalog: ProductCatalog,
) -> None:
    """Similar products should be ranked by descending cosine similarity."""
    results = catalog.find_similar_products(
        product_id="B000000001",
        limit=3,
    )

    assert results[0][0] == "B000000002"
    assert results[1][0] == "B000000003"
    assert results[2][0] == "B000000004"

    assert results[0][1] > results[1][1]


def test_find_similar_products_excludes_source_product(
    catalog: ProductCatalog,
) -> None:
    """The source product should not appear in its own results."""
    results = catalog.find_similar_products(
        product_id="B000000001",
        limit=4,
    )

    result_ids = [product_id for product_id, _ in results]

    assert "B000000001" not in result_ids


def test_find_similar_products_respects_limit(
    catalog: ProductCatalog,
) -> None:
    """Similar product retrieval should respect the requested limit."""
    results = catalog.find_similar_products(
        product_id="B000000001",
        limit=1,
    )

    assert len(results) == 1


def test_find_similar_products_supports_department_filter(
    catalog: ProductCatalog,
) -> None:
    """Similar product retrieval should apply department constraints."""
    results = catalog.find_similar_products(
        product_id="B000000001",
        limit=5,
        department="Men",
    )

    result_ids = [product_id for product_id, _ in results]

    assert result_ids == ["B000000003"]


def test_find_similar_products_rejects_non_positive_limit(
    catalog: ProductCatalog,
) -> None:
    """The similarity result limit must be positive."""
    with pytest.raises(ValueError, match="greater than zero"):
        catalog.find_similar_products(
            product_id="B000000001",
            limit=0,
        )


def test_find_similar_products_rejects_non_integer_limit(
    catalog: ProductCatalog,
) -> None:
    """The similarity result limit must be an integer."""
    with pytest.raises(TypeError, match="must be an integer"):
        catalog.find_similar_products(
            product_id="B000000001",
            limit=1.5,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------


def test_load_metadata_from_json(tmp_path: Path) -> None:
    """JSON metadata loading should return a list of records."""
    metadata_path = tmp_path / "metadata.json"
    records = [
        {
            "parent_asin": "B000000001",
            "title": "Test product",
        }
    ]

    metadata_path.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    loaded = ProductCatalog.load_metadata(metadata_path)

    assert loaded == records


def test_load_metadata_from_jsonl(tmp_path: Path) -> None:
    """JSONL metadata loading should parse one object per line."""
    metadata_path = tmp_path / "metadata.jsonl"

    records = [
        {
            "parent_asin": "B000000001",
            "title": "First product",
        },
        {
            "parent_asin": "B000000002",
            "title": "Second product",
        },
    ]

    metadata_path.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )

    loaded = ProductCatalog.load_metadata(metadata_path)

    assert loaded == records


def test_load_metadata_from_ndjson(tmp_path: Path) -> None:
    """NDJSON metadata loading should use the JSONL parser."""
    metadata_path = tmp_path / "metadata.ndjson"
    record = {
        "parent_asin": "B000000001",
        "title": "Test product",
    }

    metadata_path.write_text(
        json.dumps(record),
        encoding="utf-8",
    )

    loaded = ProductCatalog.load_metadata(metadata_path)

    assert loaded == [record]


def test_load_metadata_from_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parquet metadata loading should return records from Polars."""
    metadata_path = tmp_path / "metadata.parquet"
    metadata_path.touch()

    records = [
        {
            "parent_asin": "B000000001",
            "title": "Test product",
        }
    ]

    class MockDataFrame:
        def to_dicts(self) -> list[dict]:
            return records

    def mock_read_parquet(path: Path) -> MockDataFrame:
        assert path == metadata_path
        return MockDataFrame()

    monkeypatch.setattr(pl, "read_parquet", mock_read_parquet)

    loaded = ProductCatalog.load_metadata(metadata_path)

    assert loaded == records


def test_load_metadata_rejects_missing_file(
    tmp_path: Path,
) -> None:
    """Metadata loading should reject paths that do not exist."""
    metadata_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        ProductCatalog.load_metadata(metadata_path)


def test_load_metadata_rejects_unsupported_extension(
    tmp_path: Path,
) -> None:
    """Metadata loading should reject unsupported file extensions."""
    metadata_path = tmp_path / "metadata.csv"
    metadata_path.touch()

    with pytest.raises(ValueError, match="Unsupported metadata format"):
        ProductCatalog.load_metadata(metadata_path)


def test_load_metadata_rejects_non_array_json(
    tmp_path: Path,
) -> None:
    """JSON metadata must contain a top-level array."""
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({"parent_asin": "B000000001"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="top-level array"):
        ProductCatalog.load_metadata(metadata_path)


def test_load_metadata_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    """Malformed JSON metadata should raise ValueError."""
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        ProductCatalog.load_metadata(metadata_path)


def test_load_metadata_rejects_non_object_jsonl_record(
    tmp_path: Path,
) -> None:
    """Each JSONL line must contain a JSON object."""
    metadata_path = tmp_path / "metadata.jsonl"
    metadata_path.write_text(
        json.dumps(["not", "an", "object"]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be an object"):
        ProductCatalog.load_metadata(metadata_path)


def test_load_embeddings_from_npy(tmp_path: Path) -> None:
    """Embedding loading should read a NumPy .npy file."""
    embeddings_path = tmp_path / "embeddings.npy"
    expected = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    np.save(embeddings_path, expected)

    loaded = ProductCatalog.load_embeddings(embeddings_path)

    np.testing.assert_array_equal(loaded, expected)


def test_load_embeddings_rejects_missing_file(
    tmp_path: Path,
) -> None:
    """Embedding loading should reject missing files."""
    embeddings_path = tmp_path / "missing.npy"

    with pytest.raises(FileNotFoundError):
        ProductCatalog.load_embeddings(embeddings_path)


def test_load_embeddings_rejects_wrong_extension(
    tmp_path: Path,
) -> None:
    """Embedding loading should require the .npy extension."""
    embeddings_path = tmp_path / "embeddings.csv"
    embeddings_path.touch()

    with pytest.raises(ValueError, match="\\.npy"):
        ProductCatalog.load_embeddings(embeddings_path)


def test_load_product_ids_from_json(tmp_path: Path) -> None:
    """Product ID loading should preserve the JSON array order."""
    product_ids_path = tmp_path / "product_ids.json"
    expected = ["B000000001", "B000000002"]

    product_ids_path.write_text(
        json.dumps(expected),
        encoding="utf-8",
    )

    loaded = ProductCatalog.load_product_ids(product_ids_path)

    assert loaded == tuple(expected)


def test_load_product_ids_rejects_non_array_json(
    tmp_path: Path,
) -> None:
    """Product ID JSON must contain a top-level array."""
    product_ids_path = tmp_path / "product_ids.json"
    product_ids_path.write_text(
        json.dumps({"product_id": "B000000001"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="top-level array"):
        ProductCatalog.load_product_ids(product_ids_path)


def test_load_product_ids_rejects_invalid_json(
    tmp_path: Path,
) -> None:
    """Malformed product ID JSON should raise ValueError."""
    product_ids_path = tmp_path / "product_ids.json"
    product_ids_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid product ID JSON"):
        ProductCatalog.load_product_ids(product_ids_path)


def test_load_product_ids_rejects_duplicate_ids(
    tmp_path: Path,
) -> None:
    """The product ID loader should reject duplicate IDs."""
    product_ids_path = tmp_path / "product_ids.json"
    product_ids_path.write_text(
        json.dumps(["B000000001", "B000000001"]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be unique"):
        ProductCatalog.load_product_ids(product_ids_path)


def test_from_config_loads_catalog(
    tmp_path: Path,
) -> None:
    """Catalog construction from configuration should load all files."""
    metadata_path = tmp_path / "metadata.json"
    embeddings_path = tmp_path / "embeddings.npy"
    product_ids_path = tmp_path / "product_ids.json"

    records = [
        {
            "parent_asin": "B000000001",
            "title": "Test product",
        }
    ]

    metadata_path.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    np.save(
        embeddings_path,
        np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
    )

    product_ids_path.write_text(
        json.dumps(["B000000001"]),
        encoding="utf-8",
    )

    config = CatalogConfig(
        metadata_path=metadata_path,
        embeddings_path=embeddings_path,
        product_ids_path=product_ids_path,
        embedding_dimension=3,
    )

    catalog = ProductCatalog.from_config(config)

    assert len(catalog) == 1
    assert catalog.get_product("B000000001").metadata["title"] == "Test product"


def test_from_config_rejects_missing_required_paths() -> None:
    """Catalog construction should reject incomplete path configuration."""
    config = CatalogConfig()

    with pytest.raises(ValueError, match="missing required paths"):
        ProductCatalog.from_config(config)
