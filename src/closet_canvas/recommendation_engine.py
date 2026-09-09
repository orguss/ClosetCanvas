from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PRODUCT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "products.json"
)

EMBEDDING_FILE = (
    PROJECT_ROOT
    / "embeddings"
    / "combined_embeddings.npy"
)

PRODUCT_IDS_FILE = (
    PROJECT_ROOT
    / "embeddings"
    / "product_ids.json"
)


class RecommendationEngine:
    """Embedding-based personalized recommendation engine."""

    def __init__(
        self,
        products_path: Path = PRODUCT_FILE,
        embeddings_path: Path = EMBEDDING_FILE,
        product_ids_path: Path = PRODUCT_IDS_FILE,
    ) -> None:

        self.products_path = Path(
            products_path
        )

        self.embeddings_path = Path(
            embeddings_path
        )

        self.product_ids_path = Path(
            product_ids_path
        )

        self.products = self._load_products()
        self.embeddings = self._load_embeddings()
        self.product_ids = self._load_product_ids()

        self._validate_alignment()

        self.id_to_index = {
            product_id: index
            for index, product_id
            in enumerate(self.product_ids)
        }

    def _load_products(self) -> list[dict]:
        if not self.products_path.exists():
            raise FileNotFoundError(
                f"Products file not found:\n"
                f"{self.products_path}"
            )

        with self.products_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            products = json.load(file)

        if not isinstance(products, list):
            raise ValueError(
                "products.json must contain a list."
            )

        return products

    def _load_embeddings(self) -> np.ndarray:
        if not self.embeddings_path.exists():
            raise FileNotFoundError(
                f"Embedding file not found:\n"
                f"{self.embeddings_path}\n\n"
                "Run create_file_embeddings first."
            )

        embeddings = np.load(
            self.embeddings_path
        ).astype(
            np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Product embeddings must be a 2D matrix."
            )

        return self._normalize_rows(
            embeddings
        )

    def _load_product_ids(self) -> list[str]:
        if not self.product_ids_path.exists():
            raise FileNotFoundError(
                f"Product ID file not found:\n"
                f"{self.product_ids_path}"
            )

        with self.product_ids_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            product_ids = json.load(file)

        if not isinstance(
            product_ids,
            list,
        ):
            raise ValueError(
                "product_ids.json must contain a list."
            )

        return [
            str(product_id)
            for product_id in product_ids
        ]

    def _validate_alignment(self) -> None:
        if len(self.products) != len(
            self.embeddings
        ):
            raise ValueError(
                "Product count does not match "
                f"embedding count: "
                f"{len(self.products)} vs "
                f"{len(self.embeddings)}"
            )

        if len(self.products) != len(
            self.product_ids
        ):
            raise ValueError(
                "Product count does not match "
                f"product ID count: "
                f"{len(self.products)} vs "
                f"{len(self.product_ids)}"
            )

        product_ids = [
            str(product["product_id"])
            for product in self.products
        ]

        if len(product_ids) != len(
            set(product_ids)
        ):
            raise ValueError(
                "Duplicate product IDs found in products.json."
            )

        if len(self.product_ids) != len(
            set(self.product_ids)
        ):
            raise ValueError(
                "Duplicate product IDs found in "
                "product_ids.json."
            )

        for index, product in enumerate(
            self.products
        ):
            product_id = str(
                product["product_id"]
            )

            embedding_id = str(
                self.product_ids[index]
            )

            if product_id != embedding_id:
                raise ValueError(
                    "Product/embedding alignment "
                    f"error at index {index}: "
                    f"products.json={product_id}, "
                    f"product_ids.json={embedding_id}"
                )

    @staticmethod
    def _normalize_rows(
        matrix: np.ndarray,
    ) -> np.ndarray:

        norms = np.linalg.norm(
            matrix,
            axis=1,
            keepdims=True,
        )

        return matrix / np.clip(
            norms,
            1e-12,
            None,
        )

    @staticmethod
    def _normalize_vector(
        vector: np.ndarray,
    ) -> np.ndarray:

        vector = np.asarray(
            vector,
            dtype=np.float32,
        )

        norm = np.linalg.norm(
            vector
        )

        if norm <= 1e-12:
            return np.zeros_like(
                vector,
                dtype=np.float32,
            )

        return vector / norm

    @property
    def embedding_dimension(self) -> int:
        return int(
            self.embeddings.shape[1]
        )

    @property
    def product_count(self) -> int:
        return len(self.products)

    def get_candidates(
        self,
        department: str | None = None,
        excluded_ids: set[str] | None = None,
    ) -> list[int]:

        excluded_ids = (
            excluded_ids or set()
        )

        excluded_ids = {
            str(product_id)
            for product_id in excluded_ids
        }

        department_filter = (
            department.lower().strip()
            if department
            else None
        )

        candidates = []

        for index, product in enumerate(
            self.products
        ):
            product_id = str(
                product["product_id"]
            )

            if product_id in excluded_ids:
                continue

            if department_filter:
                product_department = str(
                    product.get(
                        "department",
                        "",
                    )
                ).lower()

                if (
                    department_filter
                    not in product_department
                ):
                    continue

            candidates.append(index)

        return candidates

    def get_product(
        self,
        index: int,
    ) -> dict:

        if index < 0 or index >= len(
            self.products
        ):
            raise IndexError(
                f"Invalid product index: {index}"
            )

        return self.products[index]

    def get_product_by_id(
        self,
        product_id: str,
    ) -> dict:

        index = self.get_index(
            product_id
        )

        return self.get_product(index)

    def get_embedding(
        self,
        index: int,
    ) -> np.ndarray:

        if index < 0 or index >= len(
            self.embeddings
        ):
            raise IndexError(
                f"Invalid product index: {index}"
            )

        return self.embeddings[index]

    def get_index(
        self,
        product_id: str,
    ) -> int:

        product_id = str(
            product_id
        )

        try:
            return self.id_to_index[
                product_id
            ]

        except KeyError as exc:
            raise KeyError(
                f"Unknown product ID: {product_id}"
            ) from exc

    def get_id(
        self,
        index: int,
    ) -> str:

        if index < 0 or index >= len(
            self.product_ids
        ):
            raise IndexError(
                f"Invalid product index: {index}"
            )

        return self.product_ids[index]

    def recommend(
        self,
        preference_vector: np.ndarray | None,
        top_k: int = 5,
        department: str | None = None,
        excluded_ids: set[str] | None = None,
        diversity: float = 0.15,
    ) -> list[int]:

        if top_k <= 0:
            return []

        candidates = self.get_candidates(
            department=department,
            excluded_ids=excluded_ids,
        )

        if not candidates:
            return []

        top_k = min(
            top_k,
            len(candidates),
        )

        candidate_embeddings = (
            self.embeddings[candidates]
        )

        if preference_vector is None:
            preference = np.zeros(
                self.embedding_dimension,
                dtype=np.float32,
            )
        else:
            preference = np.asarray(
                preference_vector,
                dtype=np.float32,
            )

            if preference.ndim != 1:
                raise ValueError(
                    "Preference vector must be 1D."
                )

            if len(preference) != (
                self.embedding_dimension
            ):
                raise ValueError(
                    "Preference vector dimension "
                    f"{len(preference)} does not match "
                    f"embedding dimension "
                    f"{self.embedding_dimension}."
                )

            preference = self._normalize_vector(
                preference
            )

        scores = (
            candidate_embeddings
            @ preference
        )

        selected_positions = []

        remaining = list(
            range(len(candidates))
        )

        preference_is_empty = (
            np.linalg.norm(preference)
            <= 1e-12
        )

        while (
            remaining
            and len(selected_positions)
            < top_k
        ):
            best_position = None
            best_score = -np.inf

            for position in remaining:
                relevance = float(
                    scores[position]
                )

                if not selected_positions:
                    redundancy = 0.0

                else:
                    selected_embeddings = (
                        candidate_embeddings[
                            selected_positions
                        ]
                    )

                    similarities = (
                        candidate_embeddings[
                            position
                        ]
                        @ selected_embeddings.T
                    )

                    redundancy = float(
                        np.max(similarities)
                    )

                if preference_is_empty:
                    final_score = (
                        -redundancy
                    )

                else:
                    final_score = (
                        relevance
                        - diversity
                        * redundancy
                    )

                if (
                    final_score > best_score
                ):
                    best_score = final_score
                    best_position = position

            selected_positions.append(
                best_position
            )

            remaining.remove(
                best_position
            )

        return [
            candidates[position]
            for position in selected_positions
        ]