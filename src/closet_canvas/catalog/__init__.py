"""Products, their photo embeddings and metadata, and where they are kept."""

from closet_canvas.catalog.adapters.config import CatalogConfig
from closet_canvas.catalog.adapters.directory import (
    DEFAULT_EMBEDDINGS_FILE,
    load_catalog,
)
from closet_canvas.catalog.adapters.image_cache import cache_images, items_from_metadata
from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.catalog.adapters.products_table import (
    LoadReport,
    active_products,
    load_products,
    save_products,
)
from closet_canvas.catalog.domain.attributes import (
    ItemAttributes,
    accuracy,
    coverage,
    extract_attributes,
)
from closet_canvas.catalog.domain.product import Product

__all__ = [
    "DEFAULT_EMBEDDINGS_FILE",
    "CatalogConfig",
    "ItemAttributes",
    "LoadReport",
    "Product",
    "ProductCatalog",
    "accuracy",
    "active_products",
    "cache_images",
    "coverage",
    "extract_attributes",
    "items_from_metadata",
    "load_catalog",
    "load_products",
    "save_products",
]
