from __future__ import annotations

import numpy as np


class PreferenceModel:
    """
    Online user preference representation.

    A ranking is converted into centered weights:

        best       -> +1
        ...
        middle     ->  0
        ...
        worst      -> -1

    The resulting weighted product representation becomes
    the user's current preference vector.
    """

    def __init__(
        self,
        embedding_dim: int,
        learning_rate: float = 0.20,
    ) -> None:

        if embedding_dim <= 0:
            raise ValueError(
                "embedding_dim must be positive."
            )

        if not 0.0 < learning_rate <= 1.0:
            raise ValueError(
                "learning_rate must be in (0, 1]."
            )

        self.embedding_dim = int(
            embedding_dim
        )

        self.learning_rate = float(
            learning_rate
        )

        self.preference = np.zeros(
            self.embedding_dim,
            dtype=np.float32,
        )

        self.num_updates = 0

    @staticmethod
    def ranking_weights(
        number_of_items: int,
    ) -> np.ndarray:

        if number_of_items <= 0:
            raise ValueError(
                "number_of_items must be positive."
            )

        if number_of_items == 1:
            return np.array(
                [1.0],
                dtype=np.float32,
            )

        return np.linspace(
            1.0,
            -1.0,
            number_of_items,
            dtype=np.float32,
        )

    def update(
        self,
        embeddings: np.ndarray,
        ranking: list[int],
    ) -> np.ndarray:

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "embeddings must be a 2D matrix."
            )

        if embeddings.shape[1] != (
            self.embedding_dim
        ):
            raise ValueError(
                "Embedding dimension mismatch: "
                f"received {embeddings.shape[1]}, "
                f"expected {self.embedding_dim}."
            )

        if len(ranking) != len(
            embeddings
        ):
            raise ValueError(
                "ranking length must match "
                "number of embeddings."
            )

        if not ranking:
            raise ValueError(
                "ranking cannot be empty."
            )

        ranking = [
            int(index)
            for index in ranking
        ]

        if sorted(ranking) != list(
            range(len(ranking))
        ):
            raise ValueError(
                "ranking must contain every item "
                "index exactly once."
            )

        weights = self.ranking_weights(
            len(ranking)
        )

        update = np.zeros(
            self.embedding_dim,
            dtype=np.float32,
        )

        for position, item_index in enumerate(
            ranking
        ):
            update += (
                weights[position]
                * embeddings[item_index]
            )

        update_norm = np.linalg.norm(
            update
        )

        if update_norm > 1e-12:
            update /= update_norm

        if self.num_updates == 0:
            self.preference = update

        else:
            self.preference = (
                (
                    1.0
                    - self.learning_rate
                )
                * self.preference
                + self.learning_rate
                * update
            )

        preference_norm = np.linalg.norm(
            self.preference
        )

        if preference_norm > 1e-12:
            self.preference /= preference_norm

        self.num_updates += 1

        return self.preference.copy()

    def score(
        self,
        embeddings: np.ndarray,
    ) -> np.ndarray:

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "embeddings must be a 2D matrix."
            )

        if embeddings.shape[1] != (
            self.embedding_dim
        ):
            raise ValueError(
                "Embedding dimension mismatch."
            )

        return embeddings @ self.preference

    def reset(self) -> None:

        self.preference = np.zeros(
            self.embedding_dim,
            dtype=np.float32,
        )

        self.num_updates = 0