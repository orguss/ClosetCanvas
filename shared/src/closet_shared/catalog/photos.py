"""Where a product's photo is kept."""

from pathlib import Path


def photo_path(image_dir: Path, product_id: str) -> Path:
    return image_dir / f"{product_id}.jpg"
