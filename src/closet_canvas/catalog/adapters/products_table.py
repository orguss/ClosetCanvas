"""Products in Postgres: the catalog load writes them, the app reads them."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import (
    ARRAY,
    Boolean,
    Column,
    DateTime,
    Engine,
    LargeBinary,
    Table,
    Text,
    all_,
    func,
    literal,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert

from closet_canvas.catalog.adapters.directory import load_catalog
from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.platform import metadata

# Little-endian float32, whatever machine writes or reads the bytes.
EMBEDDING_DTYPE = "<f4"

# The "No image available" picture Amazon serves for a listing without a photo.
PLACEHOLDER_PHOTO_SHA256 = (
    "a2f5d79c24c77fe758e275f3ffb35978eb9ffebe3879c29b6592dbb9a9ebd8ab"
)

products = Table(
    "products",
    metadata,
    Column("product_id", Text, primary_key=True),
    Column("title", Text, nullable=False),
    Column("clothing_type", Text),
    Column("department", Text),
    Column("categories", ARRAY(Text), nullable=False),
    Column("embedding", LargeBinary, nullable=False),
    # Model, revision and dimension. Vectors compare only within one value of this.
    Column("embedding_model", Text, nullable=False),
    # Inactive products are never recommended; stored slates still show them.
    Column("active", Boolean, nullable=False),
    Column(
        "updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
)


@dataclass(frozen=True, slots=True)
class LoadReport:
    active: int
    without_photo: int
    retired: int


def save_products(engine: Engine, catalog_dir: Path, image_dir: Path) -> LoadReport:
    """Make a catalog directory the active catalog. Products without a photo are left out."""
    catalog = load_catalog(catalog_dir)
    dimension = catalog.embeddings.shape[1]
    model = _embedding_model(catalog_dir, dimension)
    rows = [
        {
            "product_id": product_id,
            "title": item["title"],
            "clothing_type": item.get("clothing_type"),
            "department": item.get("department"),
            "categories": item.get("categories") or [],
            "embedding": np.asarray(vector, dtype=EMBEDDING_DTYPE).tobytes(),
            "embedding_model": model,
            "active": True,
        }
        for product_id, vector in zip(
            catalog.product_ids, catalog.embeddings, strict=True
        )
        if _has_photo(image_dir / f"{product_id}.jpg")
        for item in [catalog.get_metadata(product_id)]
    ]
    loaded = [row["product_id"] for row in rows]
    if not rows:
        raise ValueError(f"no product in {catalog_dir} has a photo in {image_dir}")

    with engine.begin() as connection:
        stored = set(connection.scalars(select(products.c.embedding_model).distinct()))
        if stored - {model}:
            raise ValueError(
                f"the database holds embeddings from {', '.join(sorted(stored))}; "
                f"this catalog uses {model}, and saved tastes do not carry over. "
                "Load it into a new database"
            )
        retired = connection.execute(
            update(products)
            .where(
                products.c.active,
                # One array parameter: a statement takes at most 65,535 of them.
                products.c.product_id != all_(literal(loaded, ARRAY(Text))),
            )
            .values(active=False, updated_at=func.now())
        ).rowcount
        upsert = insert(products)
        connection.execute(
            upsert.on_conflict_do_update(
                index_elements=[products.c.product_id],
                set_={
                    **{
                        name: upsert.excluded[name]
                        for name in rows[0]
                        if name != "product_id"
                    },
                    "updated_at": func.now(),
                },
            ),
            rows,
        )
    return LoadReport(
        active=len(rows), without_photo=len(catalog) - len(rows), retired=retired
    )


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
            "The database has no products. Run: python -m closet_canvas load-catalog"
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


def active_products(catalog: ProductCatalog) -> ProductCatalog:
    """The catalog without its inactive products."""
    active = [pid for pid in catalog.product_ids if catalog.get_metadata(pid)["active"]]
    return ProductCatalog(
        embeddings=catalog.embeddings[
            [catalog.product_to_index[pid] for pid in active]
        ],
        product_ids=active,
        metadata_records=[catalog.get_metadata(pid) for pid in active],
    )


def _embedding_model(catalog_dir: Path, dimension: int) -> str:
    manifest = json.loads((catalog_dir / "manifest.json").read_text(encoding="utf-8"))
    return f"{manifest['model_id']}@{manifest['snapshot']}/{dimension}"


def _has_photo(path: Path) -> bool:
    return (
        path.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest() != PLACEHOLDER_PHOTO_SHA256
    )
