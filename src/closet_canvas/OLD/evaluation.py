"""
evaluation.py
-------------
Two things live here:

1. `RoundLogger`: lightweight tracker the CLI uses to record per-round
   average reward, so users/devs can see the "observable improvement in
   recommendation relevance across multiple rounds" the acceptance
   criteria asks for, without needing a database.

2. `SyntheticUser` + `simulate_session`: an OFFLINE evaluation harness.
   Since there's no persistent ground-truth preference for a real human,
   we validate the learning loop itself by simulating a user with a
   hidden linear preference vector over the same feature space, having
   them rank items consistently with that hidden preference (plus noise),
   and checking that mean reward trends upward across rounds. This is the
   standard way to sanity-check a bandit's regret/learning curve offline
   before trusting it with real interactive feedback.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .recommender import RecommenderSession


@dataclass
class RoundLogger:
    """Tracks per-round diagnostics. See module docstring below __init__ note."""
    top_pick_rewards: list[float] = field(default_factory=list)

    def log(self, ranking: list[int], k: int, top_pick_local_idx: int = 0) -> float:
        rewards = [(k - r) / (k - 1) for r in ranking]
        top_reward = rewards[top_pick_local_idx]
        self.top_pick_rewards.append(top_reward)
        return float(np.mean(rewards))

    def summary(self) -> str:
        if not self.top_pick_rewards:
            return "No rounds recorded yet."
        lines = [f"Round {i+1}: agent's top pick got reward = {r:.3f}"
                 for i, r in enumerate(self.top_pick_rewards)]
        if len(self.top_pick_rewards) >= 4:
            n = len(self.top_pick_rewards)
            first_half = np.mean(self.top_pick_rewards[: n // 2])
            second_half = np.mean(self.top_pick_rewards[n // 2:])
            trend = "improving" if second_half > first_half else "flat/insufficient data"
            lines.append(f"First-half avg: {first_half:.3f}  |  Second-half avg: {second_half:.3f}  ->  Trend: {trend}")
        else:
            lines.append("Trend: insufficient data (need more rounds)")
        return "\n".join(lines)


class SyntheticUser:
    """A simulated user with a fixed hidden linear preference over item features."""

    def __init__(self, n_features: int, seed: int = 7, noise: float = 0.15):
        rng = np.random.default_rng(seed)
        self.true_theta = rng.normal(size=n_features)
        self.true_theta /= np.linalg.norm(self.true_theta)
        self.noise = noise
        self.rng = rng

    def rank(self, item_features: np.ndarray) -> list[int]:
        """Rank items 1 (best) .. k (worst) according to hidden preference + noise."""
        scores = item_features @ self.true_theta
        scores = scores + self.rng.normal(scale=self.noise, size=scores.shape)
        order = np.argsort(-scores)  # best first
        ranks = np.empty(len(scores), dtype=int)
        for rank_pos, item_pos in enumerate(order):
            ranks[item_pos] = rank_pos + 1
        return ranks.tolist()


def simulate_session(n_rounds: int = 20, n_items: int = 500, seed: int = 7, catalog_path: str | None = None):
    """
    Run a fully offline simulated session. Returns (logger, true_score_trace),
    where true_score_trace[t] = mean dot-product of the t-th round's shown
    items against the synthetic user's HIDDEN true preference vector -- the
    most direct, non-tautological measure of "is the agent learning what
    this user actually likes" available in an offline harness.
    """
    session = RecommenderSession(catalog_path=catalog_path, n_items=n_items, seed=seed)
    user = SyntheticUser(n_features=session.X.shape[1], seed=seed)
    logger = RoundLogger()
    true_score_trace = []

    for _ in range(n_rounds):
        indices = session.next_round()
        shown_features = session.X[indices]
        true_score_trace.append(float(np.mean(shown_features @ user.true_theta)))
        ranking = user.rank(shown_features)
        session.submit_ranking(indices, ranking)
        logger.log(ranking, k=len(indices))

    return logger, true_score_trace


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=str, default=None, help="Path to catalog data (JSON, CSV, JSONL)")
    parser.add_argument("--n-rounds", type=int, default=40)
    parser.add_argument("--n-items", type=int, default=500)
    args = parser.parse_args()

    logger, trace = simulate_session(n_rounds=args.n_rounds, n_items=args.n_items, catalog_path=args.catalog)
    print(logger.summary())
    print(f"\nMean true-preference score of shown items, first 10 rounds: {np.mean(trace[:10]):.4f}")
    print(f"Mean true-preference score of shown items, last 10 rounds:  {np.mean(trace[-10:]):.4f}")
