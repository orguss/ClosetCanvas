# LinUCB learns user preferences from item text features.
# Recommends top-5 unseen items using UCB scores.
# Learns from the user's ranking of all 5 items.
# Exploration decreases as more feedback is collected.
# Evaluated offline with simulated user preferences.
# In simple terms, it is a recommendation algorithm that learns what a user likes while also trying new things.


from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class Agent:

    def __init__(
        self,
        n_features: int,
        alpha0: float = 1.5,
        ridge_lambda: float = 1.0,
    ):
        self.d = n_features
        self.alpha0 = alpha0
        self.ridge_lambda = ridge_lambda
        self.A = ridge_lambda * np.eye(self.d, dtype=np.float64)
        self.b = np.zeros(self.d, dtype=np.float64)
        self.round_count = 0

    # Reduce exploration as the agent gets more feedback. Let's see if this is enough to avoid the over-exploration in the first version of the agent.
    def _alpha(self) -> float:
        return self.alpha0 / np.sqrt(1 + self.round_count)

    # Give each item a score based on its predicted reward and uncertainty.
    def score_items(self, X: np.ndarray) -> np.ndarray:
        A_inv = np.linalg.inv(self.A)
        theta = A_inv @ self.b

        mean_scores = X @ theta
        uncertainty = np.sqrt(
            np.einsum("ij,jk,ik->i", X, A_inv, X)
        )

        return mean_scores + self._alpha() * uncertainty

    # Pick the highest-scoring items.
    def select_top_k(
        self,
        X: np.ndarray,
        k: int = 5,
        exclude: Sequence[int] = (),
    ) -> list[int]:
        scores = self.score_items(X)

        if exclude:
            scores = scores.copy()
            scores[list(exclude)] = -np.inf

        top_k = np.argsort(-scores)[:k]
        return top_k.tolist()

    # Update the model using feedback for one item at a time.
    def update(self, x: np.ndarray, reward: float) -> None:
        x = x.reshape(-1, 1).astype(np.float64)
        self.A += x @ x.T
        self.b += (reward * x).flatten()

    # Learn from all ranked items and then move to the next round.
    def update_batch(
        self,
        X: np.ndarray,
        rewards: Sequence[float],
    ) -> None:
        for x, r in zip(X, rewards):
            self.update(x, r)

        self.round_count += 1

    # Convert a ranking into a reward between 0 and 1. This is a simple linear mapping: rank 1 gets reward 1, rank k gets reward 0, and ranks in between are linearly interpolated.
    @staticmethod
    def rank_to_reward(rank: int, k: int = 5) -> float:
        return (k - rank) / (k - 1)
