"""Reading the products table."""

import numpy as np
from sqlalchemy import Engine, select

from closet_shared.catalog.product_catalog import ProductCatalog
from closet_shared.db import products

# Little-endian float32, whatever machine writes or reads the bytes.
EMBEDDING_DTYPE = "<f4"


def load_products(engine: Engine) -> ProductCatalog:
    """Read every product into memory, inactive ones included (metadata ``active``)."""
    with engine.connect() as connection:
        rows = (
            connection.execute(select(products).order_by(products.c.product_id))
            .mappings()
            .all()
        )
    if not rows:
        raise RuntimeError(
            "The database has no products. Run: python -m closet_pipeline load-catalog"
        )
    embeddings = np.frombuffer(
        b"".join(row["embedding"] for row in rows), dtype=EMBEDDING_DTYPE
    ).reshape(len(rows), -1)
    return ProductCatalog(
        embeddings=embeddings,
        product_ids=[row["product_id"] for row in rows],
        metadata_records=[
            {
                "parent_asin": row["product_id"],
                "title": row["title"],
                "clothing_type": row["clothing_type"],
                "department": row["department"],
                "categories": row["categories"],
                "active": row["active"],
            }
            for row in rows
        ],
    )


def active_ids(catalog: ProductCatalog) -> tuple[str, ...]:
    return tuple(
        product_id
        for product_id in catalog.product_ids
        if catalog.get_metadata(product_id)["active"]
    )


def active_products(catalog: ProductCatalog) -> ProductCatalog:
    """For the simulator, which has no stored slates that still show retired products."""
    active = active_ids(catalog)
    return ProductCatalog(
        embeddings=catalog.embeddings[
            [catalog.product_to_index[pid] for pid in active]
        ],
        product_ids=active,
        metadata_records=[catalog.get_metadata(pid) for pid in active],
    )
