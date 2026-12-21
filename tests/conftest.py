import os

import numpy as np
import pytest

from closet_canvas.catalog.adapters.product_catalog import ProductCatalog

# The sizing settings (closet_canvas.sizing.application.settings) are built at import,
# so these are set before any test imports them: tests never read a developer's .env
# or a shell-exported HF_TOKEN.
os.environ["APP_ENV_FILE"] = ""
os.environ["HF_TOKEN"] = "unit-test-placeholder"


@pytest.fixture
def product_ids() -> list[str]:
    """Return an ordered collection of test product IDs."""
    return ["B000000001", "B000000002", "B000000003", "B000000004"]


@pytest.fixture
def metadata_records() -> list[dict]:
    """Return metadata records corresponding to the test products."""
    return [
        {
            "parent_asin": "B000000001",
            "title": "Men's black shirt",
            "department": "Men",
            "main_category": "Clothing",
            "images": {
                "hi_res": "https://example.com/black-shirt-hi.jpg",
                "large": "https://example.com/black-shirt-large.jpg",
                "thumb": "https://example.com/black-shirt-thumb.jpg",
            },
        },
        {
            "parent_asin": "B000000002",
            "title": "Women's blue shirt",
            "department": "Women",
            "main_category": "Clothing",
            "images": [
                {
                    "hi_res": "https://example.com/blue-shirt-hi.jpg",
                    "large": "https://example.com/blue-shirt-large.jpg",
                }
            ],
        },
        {
            "parent_asin": "B000000003",
            "title": "Men's black trousers",
            "department": "Men",
            "main_category": "Clothing",
            "images": None,
        },
        {
            "parent_asin": "B000000004",
            "title": "Women's red dress",
            "department": "Women",
            "main_category": "Clothing",
            "images": {
                "large": "https://example.com/red-dress-large.jpg",
            },
        },
    ]


@pytest.fixture
def embeddings() -> np.ndarray:
    """Return a deterministic embedding matrix with four dimensions."""
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def catalog(
    embeddings: np.ndarray,
    product_ids: list[str],
    metadata_records: list[dict],
) -> ProductCatalog:
    """Return a catalog using the shared test data."""
    return ProductCatalog(
        embeddings=embeddings,
        product_ids=product_ids,
        metadata_records=metadata_records,
    )
