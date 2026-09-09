"""
cli.py
------
Command-line interaction loop. This is the only module that does I/O with
a human. Everything else (data, features, RL, orchestration) is CLI-agnostic
so a future web UI can reuse it unchanged (per the "future extensions"
requirement).
"""

from __future__ import annotations

import argparse
import sys

from .evaluation import RoundLogger
from .recommender import RecommenderSession


def print_round(round_num: int, products) -> None:
    print(f"\n{'='*70}\nRound {round_num}: here are 5 recommendations\n{'='*70}")
    for i, p in enumerate(products, start=1):
        print(f"  {i}. {p.short_display()}")
        if p.description:
            desc = p.description if len(p.description) <= 140 else p.description[:137] + "..."
            print(f"       {desc}")


def read_ranking(n: int) -> list[int]:
    """Prompt until the user supplies a valid permutation of 1..n."""
    while True:
        raw = input(f"\nRank the {n} items above from 1 (most preferred) to {n} "
                    f"(least preferred), space or comma separated, "
                    f"in order of item 1..{n}: ").strip()
        parts = raw.replace(",", " ").split()
        if len(parts) != n:
            print(f"  Please enter exactly {n} numbers.")
            continue
        try:
            ranking = [int(p) for p in parts]
        except ValueError:
            print("  All entries must be integers.")
            continue
        if sorted(ranking) != list(range(1, n + 1)):
            print(f"  Ranking must be a permutation of 1..{n} (each rank used exactly once).")
            continue
        return ranking


def main():
    parser = argparse.ArgumentParser(description="Barebone RL Fashion Recommender (CLI)")
    parser.add_argument("--catalog", type=str, default=None,
                         help="Path to a .jsonl Amazon Clothing metadata file. "
                              "If omitted, a synthetic catalog is used.")
    parser.add_argument("--n-items", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading catalog and building the recommender... (this may take a few seconds)")
    session = RecommenderSession(catalog_path=args.catalog, n_items=args.n_items, seed=args.seed)
    logger = RoundLogger()
    print(f"Ready. Catalog size: {len(session.catalog)} items.\n")
    print("The system starts with NO knowledge of your preferences.")
    print("Type 'q' at any ranking prompt to stop.\n")

    while True:
        indices = session.next_round()
        products = session.get_products(indices)
        print_round(session.round_number, products)

        raw_check = input("\nPress Enter to rank these items, or 'q' to quit: ").strip().lower()
        if raw_check == "q":
            break

        ranking = read_ranking(len(indices))
        session.submit_ranking(indices, ranking)
        avg_reward = logger.log(ranking, k=len(indices))
        print(f"  -> Policy updated. This round's avg reward: {avg_reward:.2f}")

    print("\nSession summary:")
    print(logger.summary())
    print("\nThanks for using the RL fashion recommender!")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nSession ended.")
        sys.exit(0)
