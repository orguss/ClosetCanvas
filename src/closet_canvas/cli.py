"""The Closet Canvas command line. Run: python -m closet_canvas --help"""

from pathlib import Path

import typer

from closet_canvas.catalog import save_products
from closet_canvas.platform import DatabaseSettings, connect
from closet_canvas.platform import migrate as migrate_schema
from closet_canvas.sizing import size_extraction

app = typer.Typer(add_completion=False, help="Closet Canvas commands.")
app.command(name="size-extraction")(size_extraction)


@app.command()
def migrate() -> None:
    """Create or update the database tables. Reads CC_DATABASE_URL."""
    migrate_schema(connect(DatabaseSettings().database_url))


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
