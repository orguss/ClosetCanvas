"""Load a catalog from a directory laid out like data/embeddings/<version>/."""

from pathlib import Path

from closet_canvas.catalog.adapters.config import CatalogConfig
from closet_canvas.catalog.adapters.product_catalog import ProductCatalog
from closet_canvas.kernel import validate_id, validate_path

DEFAULT_EMBEDDINGS_FILE = "product_embeddings.npy"


def load_catalog(
    directory: str | Path,
    *,
    embeddings_file: str = DEFAULT_EMBEDDINGS_FILE,
) -> ProductCatalog:
    path = validate_path(directory, "directory")
    validate_id(embeddings_file, "embeddings_file")
    if Path(embeddings_file).name != embeddings_file or embeddings_file in {".", ".."}:
        raise ValueError("embeddings_file must be a plain filename within directory.")
    config = CatalogConfig(
        metadata_path=path / "product_catalog.parquet",
        embeddings_path=path / embeddings_file,
        product_ids_path=path / "product_ids.json",
    )
    return ProductCatalog.from_config(config)
