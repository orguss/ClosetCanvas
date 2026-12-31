"""How a catalog treats its embeddings."""

from dataclasses import dataclass

from closet_shared.kernel import (
    validate_boolean,
    validate_positive_integer,
)


@dataclass(frozen=True, slots=True)
class CatalogConfig:
    embedding_dimension: int | None = None
    normalize_embeddings: bool = True

    def __post_init__(self) -> None:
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
