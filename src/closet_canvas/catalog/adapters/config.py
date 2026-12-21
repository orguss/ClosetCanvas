"""Where a catalog's metadata, embeddings and product IDs are read from."""

from dataclasses import dataclass
from pathlib import Path

from closet_canvas.kernel import (
    validate_boolean,
    validate_path,
    validate_positive_integer,
)


@dataclass(frozen=True, slots=True)
class CatalogConfig:
    """Configure catalog metadata and embedding locations."""

    metadata_path: Path | None = None
    embeddings_path: Path | None = None
    product_ids_path: Path | None = None
    embedding_dimension: int | None = None
    normalize_embeddings: bool = True

    def __post_init__(self) -> None:
        path_fields = (
            "metadata_path",
            "embeddings_path",
            "product_ids_path",
        )

        for field_name in path_fields:
            value = getattr(self, field_name)

            if value is not None:
                object.__setattr__(
                    self,
                    field_name,
                    validate_path(value, field_name),
                )

        if self.embedding_dimension is not None:
            object.__setattr__(
                self,
                "embedding_dimension",
                validate_positive_integer(
                    self.embedding_dimension,
                    "embedding_dimension",
                ),
            )

        object.__setattr__(
            self,
            "normalize_embeddings",
            validate_boolean(
                self.normalize_embeddings,
                "normalize_embeddings",
            ),
        )
