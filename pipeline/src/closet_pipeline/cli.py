"""The data pipeline's command line. Run: python -m closet_pipeline --help"""

from pathlib import Path

import polars as pl
import typer

from closet_pipeline.catalog_load import save_products
from closet_pipeline.photos import cache_images as download_photos
from closet_pipeline.photos import items_from_metadata
from closet_pipeline.sizing import size_extraction
from closet_shared.db import DatabaseSettings, connect

app = typer.Typer(add_completion=False, help="Prepare the product catalog.")
app.command(name="size-extraction")(size_extraction)


@app.command()
def cache_images(catalog_dir: Path, image_dir: Path, retries: int = 3) -> None:
    """Download each product's main photo to IMAGE_DIR/<product_id>.jpg."""
    rows = pl.read_parquet(
        catalog_dir / "product_catalog.parquet",
        columns=["parent_asin", "main_image_url"],
    ).to_dicts()
    report = download_photos(items_from_metadata(rows), image_dir, retries=retries)
    print(
        f"downloaded={len(report.downloaded)} reused={len(report.reused)} "
        f"failed={len(report.failed)} (see {image_dir / 'failures.jsonl'} if any)"
    )


@app.command()
def load_catalog(catalog_dir: Path, image_dir: Path) -> None:
    """Make CATALOG_DIR the served catalog. IMAGE_DIR holds <product_id>.jpg photos."""
    report = save_products(
        connect(DatabaseSettings().database_url), catalog_dir, image_dir
    )
    print(
        f"{report.active} products active, {report.without_photo} left out without a "
        f"photo, {report.retired} retired"
    )


def main() -> None:
    app()
