"""Catalog configuration limits."""

import pytest

from closet_shared.catalog import CatalogConfig


def test_catalog_config_rejects_invalid_embedding_dimension() -> None:
    """Embedding dimensions must be positive integers."""
    with pytest.raises(ValueError, match="embedding_dimension"):
        CatalogConfig(embedding_dimension=0)

    with pytest.raises(ValueError, match="embedding_dimension"):
        CatalogConfig(embedding_dimension=-1)


def test_catalog_config_rejects_boolean_embedding_dimension() -> None:
    """Boolean values must not be accepted as integer dimensions."""
    with pytest.raises(ValueError, match="embedding_dimension"):
        CatalogConfig(embedding_dimension=True)
