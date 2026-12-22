"""Writing a catalog directory to the products table."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import ARRAY, Engine, Text, all_, func, literal, select, update
from sqlalchemy.dialects.postgresql import insert

from closet_pipeline.catalog_files import load_catalog
from closet_shared.catalog import EMBEDDING_DTYPE, photo_path
from closet_shared.db import products

# The "No image available" picture Amazon serves for a listing without a photo.
PLACEHOLDER_PHOTO_SHA256 = (
    "a2f5d79c24c77fe758e275f3ffb35978eb9ffebe3879c29b6592dbb9a9ebd8ab"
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
        if _has_photo(photo_path(image_dir, product_id))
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


def _embedding_model(catalog_dir: Path, dimension: int) -> str:
    manifest = json.loads((catalog_dir / "manifest.json").read_text(encoding="utf-8"))
    return f"{manifest['model_id']}@{manifest['snapshot']}/{dimension}"


def _has_photo(path: Path) -> bool:
    return (
        path.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest() != PLACEHOLDER_PHOTO_SHA256
    )
