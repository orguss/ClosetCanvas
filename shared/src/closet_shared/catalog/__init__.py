"""The product catalog in memory, and reading it from the database."""

from closet_shared.catalog.config import CatalogConfig
from closet_shared.catalog.photos import photo_path
from closet_shared.catalog.product import Product
from closet_shared.catalog.product_catalog import ProductCatalog
from closet_shared.catalog.stored import (
    EMBEDDING_DTYPE,
    active_ids,
    active_products,
    load_products,
)

__all__ = [
    "EMBEDDING_DTYPE",
    "CatalogConfig",
    "Product",
    "ProductCatalog",
    "active_ids",
    "active_products",
    "load_products",
    "photo_path",
]
