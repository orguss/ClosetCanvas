"""
recommender.py
---------------
Orchestrates: catalog -> features -> RL agent -> recommendation rounds.

This module owns the "what has been shown" bookkeeping (so we don't
recommend the exact same item twice in a session) but deliberately owns
NO learning logic itself -- that all lives in rl_agent.py. Keeping this
separation is what the spec's "modular components" requirement is about:
data_loader, feature_extractor, rl_agent, recommender (interaction glue),
and cli (I/O) are all independently swappable.
"""

from __future__ import annotations

import random

from .data_loader import Product, load_catalog
from .feature_extractor import FeatureExtractor
from .rl_agent import Agent


class RecommenderSession:
    def __init__(
        self,
        catalog_path: str | None = None,
        n_items: int = 1000,
        n_features: int = 32,
        k_per_round: int = 5,
        seed: int = 42,
    ):
        self.k = k_per_round
        self.seed = seed
        self.rng = random.Random(seed)

        self.catalog: list[Product] = load_catalog(path=catalog_path, n_items=n_items, seed=seed)
        self.extractor = FeatureExtractor(n_components=n_features, random_state=seed)
        self.X = self.extractor.fit_transform(self.catalog)  # (n_items, d)

        self.agent = Agent(n_features=self.X.shape[1])
        self.shown_indices: set[int] = set()
        self.round_number = 0

    # ------------------------------------------------------------------
    def next_round(self) -> list[int]:
        """
        Return a list of `k` catalog indices to present to the user.
        Round 1 is uniformly random (spec: "begin with no knowledge of the
        user"); every subsequent round uses the LinUCB agent's UCB scores
        over items not yet shown this session.
        """
        self.round_number += 1
        available = [i for i in range(len(self.catalog)) if i not in self.shown_indices]

        if self.round_number == 1:
            picks = self.rng.sample(available, min(self.k, len(available)))
        else:
            X_avail = self.X[available]
            local_top = self.agent.select_top_k(X_avail, k=min(self.k, len(available)))
            picks = [available[i] for i in local_top]

        self.shown_indices.update(picks)
        return picks

    # ------------------------------------------------------------------
    def submit_ranking(self, indices: list[int], ranking: list[int]) -> None:
        """
        indices: the catalog indices that were shown (order corresponds to
                 what the user saw as items 1..k on screen).
        ranking: ranking[i] = the rank (1=best..k=worst) the user assigned
                 to indices[i].
        """
        assert len(indices) == len(ranking)
        rewards = [self.agent.rank_to_reward(r, k=len(indices)) for r in ranking]
        X_batch = self.X[indices]
        self.agent.update_batch(X_batch, rewards)

    # ------------------------------------------------------------------
    def get_products(self, indices: list[int]) -> list[Product]:
        return [self.catalog[i] for i in indices]
