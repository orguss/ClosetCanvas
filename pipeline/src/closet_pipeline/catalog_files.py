"""Reading a catalog directory laid out like data/embeddings/<version>/."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from closet_shared.catalog import ProductCatalog
from closet_shared.kernel import validate_id, validate_path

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
    return ProductCatalog(
        embeddings=np.load(path / embeddings_file, mmap_mode="r", allow_pickle=False),
        product_ids=json.loads((path / "product_ids.json").read_text(encoding="utf-8")),
        metadata_records=pl.read_parquet(path / "product_catalog.parquet").to_dicts(),
    )
