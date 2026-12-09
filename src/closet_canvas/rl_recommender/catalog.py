"""Product catalog and embedding access for the RL recommender."""

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import polars as pl
from numpy.typing import NDArray

from closet_canvas.rl_recommender.config import CatalogConfig
from closet_canvas.rl_recommender.types import Product


class ProductCatalog:
    """Provide validated product metadata and embedding access.

    The order of ``product_ids`` defines the embedding-row mapping. Metadata
    records are joined to that order through their ``parent_asin`` field.

    The catalog keeps the embedding matrix in memory or as a NumPy memory map.
    It creates Product instances on demand rather than storing one instance
    for every catalog entry.
    """

    def __init__(
        self,
        embeddings: NDArray[Any],
        product_ids: Sequence[str],
        metadata_records: Sequence[Mapping[str, Any]],
        config: CatalogConfig | None = None,
    ) -> None:
        """Initialize and validate the catalog."""
        self.config = config or CatalogConfig()

        self.product_ids = self.validate_product_ids(product_ids)
        self.product_to_index = {
            product_id: index for index, product_id in enumerate(self.product_ids)
        }

        self.metadata_by_id = self.validate_metadata(
            metadata_records,
            expected_product_ids=set(self.product_ids),
        )

        self.embeddings = self.validate_embeddings(
            embeddings,
            expected_rows=len(self.product_ids),
            expected_dimension=self.config.embedding_dimension,
        )

    @classmethod
    def from_config(cls, config: CatalogConfig) -> "ProductCatalog":
        """Load catalog data using paths defined in CatalogConfig."""
        required_paths = {
            "metadata_path": config.metadata_path,
            "embeddings_path": config.embeddings_path,
            "product_ids_path": config.product_ids_path,
        }

        missing_paths = [name for name, path in required_paths.items() if path is None]
        if missing_paths:
            raise ValueError(
                "Catalog configuration is missing required paths: "
                + ", ".join(missing_paths)
            )

        metadata_records = cls.load_metadata(config.metadata_path)
        embeddings = cls.load_embeddings(config.embeddings_path)
        product_ids = cls.load_product_ids(config.product_ids_path)

        return cls(
            embeddings=embeddings,
            product_ids=product_ids,
            metadata_records=metadata_records,
            config=config,
        )

    @staticmethod
    def load_metadata(
        metadata_path: str | Path,
    ) -> list[dict[str, Any]]:
        """Load product metadata from JSON, JSONL, NDJSON, or Parquet."""
        path = Path(metadata_path)

        if not path.is_file():
            raise FileNotFoundError(f"Metadata file does not exist: {path}")

        suffix = path.suffix.lower()

        try:
            if suffix == ".json":
                with path.open("r", encoding="utf-8") as file:
                    records = json.load(file)

                if not isinstance(records, list):
                    raise ValueError("JSON metadata must contain a top-level array.")

            elif suffix in {".jsonl", ".ndjson"}:
                records = []
                with path.open("r", encoding="utf-8") as file:
                    for line_number, line in enumerate(file, start=1):
                        if not line.strip():
                            continue

                        record = json.loads(line)
                        if not isinstance(record, Mapping):
                            raise ValueError(
                                "Each JSONL record must be an object. "
                                f"Invalid record at line {line_number}."
                            )
                        records.append(dict(record))

            elif suffix == ".parquet":
                records = pl.read_parquet(path).to_dicts()

            else:
                raise ValueError(
                    "Unsupported metadata format. "
                    "Use .json, .jsonl, .ndjson, or .parquet."
                )

        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON metadata in {path}: {error}") from error

        if not isinstance(records, list):
            raise ValueError("Metadata must contain a list of records.")

        validated_records: list[dict[str, Any]] = []

        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise ValueError(f"Metadata record at index {index} must be an object.")
            validated_records.append(dict(record))

        return validated_records

    @staticmethod
    def load_embeddings(
        embeddings_path: str | Path,
    ) -> NDArray[Any]:
        """Load an embedding matrix from a NumPy .npy file."""
        path = Path(embeddings_path)

        if not path.is_file():
            raise FileNotFoundError(f"Embedding file does not exist: {path}")

        if path.suffix.lower() != ".npy":
            raise ValueError("Embeddings must be stored in a .npy file.")

        try:
            return np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Could not load embedding matrix from {path}: {error}"
            ) from error

    @staticmethod
    def load_product_ids(
        product_ids_path: str | Path,
    ) -> list[str]:
        """Load the ordered product ID list from a JSON file."""
        path = Path(product_ids_path)

        if not path.is_file():
            raise FileNotFoundError(f"Product ID file does not exist: {path}")

        if path.suffix.lower() != ".json":
            raise ValueError("Product IDs must be stored in a .json file.")

        try:
            with path.open("r", encoding="utf-8") as file:
                product_ids = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid product ID JSON in {path}: {error}") from error

        if not isinstance(product_ids, list):
            raise ValueError("Product ID JSON must contain a top-level array.")

        return ProductCatalog.validate_product_ids(product_ids)

    @staticmethod
    def validate_product_ids(
        product_ids: Iterable[str],
    ) -> tuple[str, ...]:
        """Validate product IDs and preserve their original order."""
        if isinstance(product_ids, (str, bytes)):
            raise TypeError("Product IDs must be an iterable of strings.")

        try:
            normalized_ids = tuple(product_ids)
        except TypeError as error:
            raise TypeError("Product IDs must be an iterable of strings.") from error

        if not normalized_ids:
            raise ValueError("The product ID collection cannot be empty.")

        for index, product_id in enumerate(normalized_ids):
            if not isinstance(product_id, str):
                raise TypeError(f"Product ID at index {index} must be a string.")
            if not product_id.strip():
                raise ValueError(f"Product ID at index {index} cannot be empty.")

        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError("Product IDs must be unique.")

        return normalized_ids

    @staticmethod
    def validate_metadata(
        metadata_records: Sequence[Mapping[str, Any]],
        expected_product_ids: set[str],
    ) -> dict[str, dict[str, Any]]:
        """Validate metadata and index records by parent_asin."""
        if isinstance(metadata_records, (str, bytes)):
            raise TypeError("Metadata must be a sequence of records.")

        metadata_by_id: dict[str, dict[str, Any]] = {}

        for index, record in enumerate(metadata_records):
            if not isinstance(record, Mapping):
                raise TypeError(f"Metadata record at index {index} must be a mapping.")

            product_id = record.get("parent_asin")

            if not isinstance(product_id, str) or not product_id.strip():
                raise ValueError(
                    f"Metadata record at index {index} must contain "
                    "a non-empty string parent_asin."
                )

            if product_id in metadata_by_id:
                raise ValueError(
                    f"Duplicate metadata record for product {product_id!r}."
                )

            metadata_by_id[product_id] = dict(record)

        actual_product_ids = set(metadata_by_id)

        missing_metadata = expected_product_ids - actual_product_ids
        unexpected_metadata = actual_product_ids - expected_product_ids

        if missing_metadata or unexpected_metadata:
            details = []

            if missing_metadata:
                details.append(f"{len(missing_metadata)} product IDs have no metadata")

            if unexpected_metadata:
                details.append(
                    f"{len(unexpected_metadata)} metadata records "
                    "have no corresponding embedding"
                )

            raise ValueError(
                "Product metadata and embedding IDs do not match: " + "; ".join(details)
            )

        return metadata_by_id

    @staticmethod
    def validate_embeddings(
        embeddings: NDArray[Any],
        expected_rows: int,
        expected_dimension: int | None = None,
    ) -> NDArray[Any]:
        """Validate the shape and numerical contents of an embedding matrix."""
        embedding_matrix = np.asarray(embeddings)

        if embedding_matrix.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional matrix.")

        if embedding_matrix.shape[0] == 0:
            raise ValueError("The embedding matrix cannot be empty.")

        if embedding_matrix.shape[1] == 0:
            raise ValueError("Embedding vectors cannot have zero dimensions.")

        if embedding_matrix.shape[0] != expected_rows:
            raise ValueError(
                "The number of embedding rows must match the number "
                "of product IDs. "
                f"Expected {expected_rows}, found {embedding_matrix.shape[0]}."
            )

        if (
            expected_dimension is not None
            and embedding_matrix.shape[1] != expected_dimension
        ):
            raise ValueError(
                "Embedding dimension does not match configuration. "
                f"Expected {expected_dimension}, "
                f"found {embedding_matrix.shape[1]}."
            )

        if not np.issubdtype(embedding_matrix.dtype, np.number):
            raise TypeError("Embeddings must contain numeric values.")

        if np.issubdtype(embedding_matrix.dtype, np.complexfloating):
            raise TypeError("Complex-valued embeddings are not supported.")

        chunk_size = 65_536

        for start in range(0, embedding_matrix.shape[0], chunk_size):
            chunk = np.asarray(
                embedding_matrix[start : start + chunk_size],
                dtype=np.float32,
            )

            if not np.isfinite(chunk).all():
                raise ValueError("Embeddings must contain only finite values.")

            norms = np.linalg.norm(chunk, axis=1)

            if np.any(norms == 0):
                raise ValueError("Embedding vectors cannot have zero norm.")

        return embedding_matrix

    @staticmethod
    def normalize_embedding_matrix(
        embeddings: NDArray[Any],
    ) -> NDArray[np.float32]:
        """Return a float32 matrix with unit-normalized embedding rows."""
        embedding_matrix = np.asarray(embeddings, dtype=np.float32)

        if not np.isfinite(embedding_matrix).all():
            raise ValueError(
                "Embeddings must contain finite values before normalization."
            )

        norms = np.linalg.norm(embedding_matrix, axis=1, keepdims=True)

        if np.any(norms == 0):
            raise ValueError("Cannot normalize zero-length embedding vectors.")

        normalized = embedding_matrix / norms

        if not np.isfinite(normalized).all():
            raise ValueError("Embedding normalization produced invalid values.")

        return normalized.astype(np.float32, copy=False)

    def __len__(self) -> int:
        """Return the number of products in the catalog."""
        return len(self.product_ids)

    def __contains__(self, product_id: object) -> bool:
        """Check whether a product ID exists in the catalog."""
        return product_id in self.product_to_index

    def get_product(self, product_id: str) -> Product:
        """Return a Product instance for the requested product ID."""
        embedding_index = self.get_embedding_index(product_id)

        return Product(
            product_id=product_id,
            embedding_index=embedding_index,
            metadata=self.metadata_by_id[product_id],
        )

    def get_metadata(self, product_id: str) -> dict[str, Any]:
        """Return metadata for a product."""
        self.get_embedding_index(product_id)
        return dict(self.metadata_by_id[product_id])

    def get_embedding_index(self, product_id: str) -> int:
        """Return the embedding row associated with a product ID."""
        if not isinstance(product_id, str):
            raise TypeError("Product ID must be a string.")

        try:
            return self.product_to_index[product_id]
        except KeyError as error:
            raise KeyError(
                f"Product {product_id!r} does not exist in the catalog."
            ) from error

    def get_product_id(self, embedding_index: int) -> str:
        """Return the product ID associated with an embedding row."""
        if isinstance(embedding_index, bool) or not isinstance(
            embedding_index, Integral
        ):
            raise TypeError("Embedding index must be an integer.")

        index = int(embedding_index)

        if index < 0 or index >= len(self.product_ids):
            raise IndexError(f"Embedding index {index} is outside the catalog bounds.")

        return self.product_ids[index]

    def get_embedding(self, product_id: str) -> NDArray[np.float32]:
        """Return the embedding vector for one product."""
        index = self.get_embedding_index(product_id)

        embedding = np.asarray(
            self.embeddings[index],
            dtype=np.float32,
        )

        if not self.config.normalize_embeddings:
            return embedding

        norm = float(np.linalg.norm(embedding))

        if norm == 0.0:
            raise ValueError(f"Embedding for product {product_id!r} has zero norm.")

        return embedding / norm

    def get_embeddings(
        self,
        product_ids: Iterable[str],
    ) -> NDArray[np.float32]:
        """Return embedding vectors for multiple product IDs in input order."""
        if isinstance(product_ids, (str, bytes)):
            raise TypeError("Product IDs must be provided as an iterable.")

        try:
            requested_ids = tuple(product_ids)
        except TypeError as error:
            raise TypeError("Product IDs must be provided as an iterable.") from error

        if len(requested_ids) == 0:
            return np.empty(
                (0, self.embeddings.shape[1]),
                dtype=np.float32,
            )

        indices = [self.get_embedding_index(product_id) for product_id in requested_ids]

        embeddings = np.asarray(
            self.embeddings[indices],
            dtype=np.float32,
        )

        if not self.config.normalize_embeddings:
            return embeddings

        norms = np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True,
        )

        if np.any(norms == 0.0):
            raise ValueError("Embedding vectors cannot have zero norm.")

        return embeddings / norms

    @staticmethod
    def normalize_query_embedding(
        embedding: NDArray[Any],
    ) -> NDArray[np.float32]:
        """Validate and normalize a single query embedding."""
        query = np.asarray(embedding, dtype=np.float32)

        if query.ndim != 1:
            raise ValueError("Query embedding must be one-dimensional.")

        if query.size == 0:
            raise ValueError("Query embedding cannot be empty.")

        if not np.isfinite(query).all():
            raise ValueError("Query embedding must contain finite values.")

        norm = float(np.linalg.norm(query))

        if norm == 0:
            raise ValueError("Query embedding cannot have zero norm.")

        return query / norm

    def get_top_candidates(
        self,
        query_embedding: NDArray[Any],
        limit: int,
        product_ids: Iterable[str] | None = None,
        department: str | None = None,
        chunk_size: int = 65_536,
    ) -> tuple[str, ...]:
        """Retrieve the most similar products using chunked exact search."""
        if isinstance(limit, bool) or not isinstance(limit, Integral):
            raise TypeError("Limit must be an integer.")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral):
            raise TypeError("chunk_size must be an integer.")

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        query = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query.ndim != 1:
            raise ValueError("Query embedding must be one-dimensional.")

        if query.size == 0:
            raise ValueError("Query embedding cannot be empty.")

        if not np.isfinite(query).all():
            raise ValueError("Query embedding must contain finite values.")

        if query.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                "Query embedding dimension does not match catalog embeddings. "
                f"Expected {self.embeddings.shape[1]}, found {query.shape[0]}."
            )

        query_norm = float(np.linalg.norm(query))

        is_cold_start = query_norm == 0.0

        if not is_cold_start:
            query = query / query_norm

        if department is not None:
            if not isinstance(department, str) or not department.strip():
                raise ValueError("Department must be a non-empty string.")

            normalized_department = department.strip().casefold()
        else:
            normalized_department = None

        allowed_ids = None

        if product_ids is not None:
            requested_ids = self.validate_candidate_ids(product_ids)
            allowed_ids = set(requested_ids)

            unknown_ids = allowed_ids.difference(self.product_to_index)

            if unknown_ids:
                raise KeyError(
                    "Unknown candidate product IDs: " + ", ".join(sorted(unknown_ids))
                )

            if not allowed_ids:
                return ()

        if is_cold_start:
            rng = np.random.default_rng()

            reservoir = []
            eligible_count = 0

            catalog_size = len(self.product_ids)

            for start in range(0, catalog_size, int(chunk_size)):
                end = min(start + int(chunk_size), catalog_size)

                for index in range(start, end):
                    product_id = self.product_ids[index]

                    if allowed_ids is not None and product_id not in allowed_ids:
                        continue

                    if (
                        normalized_department is not None
                        and not self.matches_department(
                            self.metadata_by_id[product_id],
                            normalized_department,
                        )
                    ):
                        continue

                    eligible_count += 1

                    if len(reservoir) < limit:
                        reservoir.append(index)
                    else:
                        replacement_index = int(rng.integers(0, eligible_count))

                        if replacement_index < limit:
                            reservoir[replacement_index] = index

            return tuple(self.product_ids[index] for index in reservoir)

        best_indices = np.empty(0, dtype=np.int64)
        best_scores = np.empty(0, dtype=np.float32)

        catalog_size = len(self.product_ids)

        for start in range(0, catalog_size, int(chunk_size)):
            end = min(start + int(chunk_size), catalog_size)

            eligible_indices = [
                index
                for index in range(start, end)
                if (allowed_ids is None or self.product_ids[index] in allowed_ids)
                and (
                    normalized_department is None
                    or self.matches_department(
                        self.metadata_by_id[self.product_ids[index]],
                        normalized_department,
                    )
                )
            ]

            if not eligible_indices:
                continue

            indices = np.asarray(
                eligible_indices,
                dtype=np.int64,
            )

            embeddings = np.asarray(
                self.embeddings[indices],
                dtype=np.float32,
            )

            norms = np.linalg.norm(
                embeddings,
                axis=1,
            )

            valid_mask = norms > 0.0

            if not np.all(valid_mask):
                raise ValueError("Catalog contains an embedding with zero norm.")

            normalized_embeddings = embeddings / norms[:, None]

            scores = normalized_embeddings @ query

            candidate_count = min(int(limit), len(scores))

            local_indices = np.argpartition(
                -scores,
                candidate_count - 1,
            )[:candidate_count]

            chunk_best_indices = indices[local_indices]
            chunk_best_scores = scores[local_indices]

            combined_indices = np.concatenate((best_indices, chunk_best_indices))

            combined_scores = np.concatenate((best_scores, chunk_best_scores))

            ordering = np.lexsort((combined_indices, -combined_scores))

            keep_count = min(int(limit), len(ordering))
            selected = ordering[:keep_count]

            best_indices = combined_indices[selected]
            best_scores = combined_scores[selected]

        return tuple(self.product_ids[int(index)] for index in best_indices)

    def get_candidates(
        self,
        product_ids: Iterable[str] | None = None,
        department: str | None = None,
    ) -> tuple[str, ...]:
        """Return valid candidate product IDs in catalog order.

        When product_ids is supplied, the method validates every requested ID
        and returns the matching products in their original catalog order.
        An empty explicit product ID collection returns no candidates.
        """
        if product_ids is None:
            candidate_set = set(self.product_ids)
        else:
            requested_ids = self.validate_candidate_ids(product_ids)
            candidate_set = set(requested_ids)

            unknown_ids = candidate_set - set(self.product_ids)
            if unknown_ids:
                raise KeyError(
                    "Unknown candidate product IDs: " + ", ".join(sorted(unknown_ids))
                )

        if department is not None:
            if not isinstance(department, str) or not department.strip():
                raise ValueError("Department must be a non-empty string.")

            normalized_department = department.strip().casefold()

            candidate_set = {
                product_id
                for product_id in candidate_set
                if self.matches_department(
                    self.metadata_by_id[product_id],
                    normalized_department,
                )
            }

        return tuple(
            product_id for product_id in self.product_ids if product_id in candidate_set
        )

    @staticmethod
    def validate_candidate_ids(
        product_ids: Iterable[str],
    ) -> tuple[str, ...]:
        """Validate candidate IDs while allowing an empty collection."""
        if isinstance(product_ids, (str, bytes)):
            raise TypeError("Candidate IDs must be an iterable of strings.")

        try:
            candidate_ids = tuple(product_ids)
        except TypeError as error:
            raise TypeError("Candidate IDs must be an iterable of strings.") from error

        for index, product_id in enumerate(candidate_ids):
            if not isinstance(product_id, str):
                raise TypeError(f"Candidate ID at index {index} must be a string.")
            if not product_id.strip():
                raise ValueError(f"Candidate ID at index {index} cannot be empty.")

        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("Candidate IDs must be unique.")

        return candidate_ids

    @staticmethod
    def matches_department(
        metadata: Mapping[str, Any],
        department: str,
    ) -> bool:
        """Check whether metadata matches a requested department.

        Matching uses complete normalized tokens rather than substring
        matching. This prevents terms such as "Men" from matching "Women".
        """
        department_tokens = set(re.findall(r"[a-z0-9]+", department.casefold()))

        if not department_tokens:
            return False

        department_fields = (
            metadata.get("department"),
            metadata.get("main_category"),
            metadata.get("categories"),
        )

        for field_value in department_fields:
            if isinstance(field_value, str):
                values = [field_value]
            elif isinstance(field_value, Sequence) and not isinstance(
                field_value, (str, bytes)
            ):
                values = [value for value in field_value if isinstance(value, str)]
            else:
                continue

            for value in values:
                value_tokens = set(re.findall(r"[a-z0-9]+", value.casefold()))

                if department_tokens.issubset(value_tokens):
                    return True

        return False

    def get_image_reference(
        self,
        product_id: str,
        image_directory: str | Path | None = None,
    ) -> str | Path | None:
        """Return a local image path when available, otherwise an image URL.

        Amazon product metadata commonly stores image variants in an ``images``
        field. The highest-resolution available URL is preferred.
        """
        metadata = self.get_metadata(product_id)

        if image_directory is not None:
            image_path = Path(image_directory) / f"{product_id}.jpg"
            if image_path.is_file():
                return image_path

        image_urls = self.extract_image_urls(metadata.get("images"))
        if not image_urls:
            image_urls = self.extract_image_urls(
                {"hi_res": metadata.get("main_image_url")}
            )

        if not image_urls:
            return None

        return image_urls[0]

    @staticmethod
    def extract_image_urls(images: Any) -> tuple[str, ...]:
        """Extract unique HTTP(S) image URLs, preferring higher resolutions."""
        if images is None:
            return ()

        priority = ("hi_res", "large", "thumb")
        urls_by_priority: dict[str, list[str]] = {key: [] for key in priority}

        def add_url(value: Any, variant: str = "large") -> None:
            if not isinstance(value, str):
                return

            url = value.strip()
            if not url:
                return

            parsed_url = urlparse(url)

            if parsed_url.scheme not in {"http", "https"}:
                return

            if not parsed_url.netloc:
                return

            target_variant = variant if variant in urls_by_priority else "large"
            urls_by_priority[target_variant].append(url)

        if isinstance(images, Mapping):
            for variant in priority:
                value = images.get(variant)

                if isinstance(value, str):
                    add_url(value, variant)
                elif isinstance(value, Sequence) and not isinstance(
                    value, (str, bytes)
                ):
                    for item in value:
                        add_url(item, variant)

        elif isinstance(images, Sequence) and not isinstance(images, (str, bytes)):
            for image_record in images:
                if not isinstance(image_record, Mapping):
                    continue

                for variant in priority:
                    value = image_record.get(variant)

                    if isinstance(value, str):
                        add_url(value, variant)

        ordered_urls: list[str] = []
        seen_urls: set[str] = set()

        for variant in priority:
            for url in urls_by_priority[variant]:
                if url not in seen_urls:
                    seen_urls.add(url)
                    ordered_urls.append(url)

        return tuple(ordered_urls)

    def calculate_similarity(
        self,
        query_embedding: NDArray[Any],
        product_ids: Iterable[str],
    ) -> NDArray[np.float32]:
        """Calculate cosine similarity between a query and candidate products."""
        query = self.normalize_query_embedding(query_embedding)

        if query.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                "Query embedding dimension does not match catalog embeddings. "
                f"Expected {self.embeddings.shape[1]}, found {query.shape[0]}."
            )

        candidate_embeddings = self.get_embeddings(product_ids)

        if candidate_embeddings.shape[0] == 0:
            return np.empty(0, dtype=np.float32)

        candidate_norms = np.linalg.norm(
            candidate_embeddings,
            axis=1,
            keepdims=True,
        )

        if np.any(candidate_norms == 0):
            raise ValueError("Candidate embeddings cannot have zero norm.")

        normalized_candidates = candidate_embeddings / candidate_norms

        similarities = normalized_candidates @ query

        return np.asarray(similarities, dtype=np.float32)

    def find_similar_products(
        self,
        product_id: str,
        limit: int = 5,
        department: str | None = None,
    ) -> tuple[tuple[str, float], ...]:
        """Find the most similar products using exact cosine similarity.

        This method performs a linear scan over the selected candidate set.
        It is suitable for small catalogs and testing. Large catalogs should
        use an approximate nearest-neighbor index for candidate retrieval.
        """
        if isinstance(limit, bool) or not isinstance(limit, Integral):
            raise TypeError("Limit must be an integer.")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        query_embedding = self.get_embedding(product_id)

        candidate_ids = self.get_candidates(department=department)
        candidate_ids = tuple(
            candidate_id for candidate_id in candidate_ids if candidate_id != product_id
        )

        if not candidate_ids:
            return ()

        similarities = self.calculate_similarity(
            query_embedding=query_embedding,
            product_ids=candidate_ids,
        )

        ranked_indices = np.argsort(-similarities, kind="stable")[:limit]

        return tuple(
            (
                candidate_ids[int(index)],
                float(similarities[int(index)]),
            )
            for index in ranked_indices
        )
