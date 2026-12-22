"""A catalog product and its row in the embedding matrix."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from closet_canvas.kernel import validate_id, validate_nonnegative_integer


@dataclass(frozen=True, slots=True)
class Product:
    """Represent a catalog product and its embedding matrix index."""

    product_id: str
    embedding_index: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_id(self.product_id, "product_id")
        validate_nonnegative_integer(self.embedding_index, "embedding_index")

        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping.")

        object.__setattr__(self, "metadata", dict(self.metadata))
