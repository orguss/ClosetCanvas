"""Sweep the soft repeat penalty on the simulator (plan step 1.5).

Pre-registered selection rule (fixed before the sweep runs): among penalties whose
repeat share is at most ``--max-repeat-share`` (default 5%), choose the one with
the lowest mean regret. If none qualifies, the script reports that and picks none.

Repeat share = slots after round 1 that show a product already shown to that user,
divided by all slots after round 1.

Run: uv run --locked python scripts/sweep_repeat_penalty.py data/embeddings/embeddinggemma2_1k_v1
"""

# ruff: noqa: E402  (env vars must be set before NumPy is imported)

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import typer

from closet_canvas.catalog import load_catalog
from closet_canvas.evaluation import (
    PROFILES,
    SyntheticUser,
    build_recommender,
    run_rounds,
)

app = typer.Typer(add_completion=False)
PENALTIES = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
PERSONAS = ("stable", "evolving", "narrow", "diverse", "noisy")


def _run_unit(task: tuple[str, float, int, int, str, int]) -> dict:
    catalog_dir, penalty, seed, users, persona, max_showings = task
    catalog = load_catalog(catalog_dir)
    rng = np.random.default_rng(seed)
    regrets: list[float] = []
    slots = repeats = 0
    for index in range(users):
        anchor_ids = rng.choice(
            len(catalog), size=PROFILES[persona].anchors, replace=False
        )
        user = SyntheticUser(
            user_id=f"sweep-{persona}-{index:03d}",
            anchors=catalog.embeddings[anchor_ids],
            profile=PROFILES[persona],
            seed=int(rng.integers(0, 2**31)),
        )
        with tempfile.TemporaryDirectory() as storage:
            recommender = build_recommender(
                catalog,
                Path(storage),
                policy="btucb",
                candidate_pool=100,
                seed=int(rng.integers(0, 2**31)),
                repeat_penalty=penalty,
                max_showings=max_showings,
            )
            results = run_rounds(recommender, user, rounds=30)
        seen: set[str] = set(results[0].shown_product_ids)
        for result in results[1:]:
            for product_id in result.shown_product_ids:
                slots += 1
                repeats += product_id in seen
            seen.update(result.shown_product_ids)
        regrets.extend(result.regret for result in results)
    return {
        "penalty": penalty,
        "persona": persona,
        "seed": seed,
        "slots": slots,
        "repeats": repeats,
        "regrets": regrets,
    }


@app.command()
def main(
    catalog_dir: Path,
    output: Path = Path("docs/results/repeat-penalty-sweep/summary.json"),
    seeds: int = 3,
    users: int = 40,
    workers: int = 8,
    max_repeat_share: float = 0.05,
    max_showings: int = 2,
) -> None:
    tasks = [
        (str(catalog_dir), penalty, seed, users, persona, max_showings)
        for penalty in PENALTIES
        for persona in PERSONAS
        for seed in range(1, seeds + 1)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        units = list(pool.map(_run_unit, tasks))

    table = []
    for penalty in PENALTIES:
        rows = [unit for unit in units if unit["penalty"] == penalty]
        slots = sum(unit["slots"] for unit in rows)
        repeats = sum(unit["repeats"] for unit in rows)
        regrets = [value for unit in rows for value in unit["regrets"]]
        table.append(
            {
                "penalty": penalty,
                "repeat_share": repeats / slots if slots else 0.0,
                "mean_regret": float(np.mean(regrets)),
            }
        )

    qualifying = [row for row in table if row["repeat_share"] <= max_repeat_share]
    chosen = (
        min(qualifying, key=lambda row: row["mean_regret"])["penalty"]
        if qualifying
        else None
    )
    summary = {
        "rule": f"lowest mean regret with repeat share <= {max_repeat_share}",
        "chosen_penalty": chosen,
        "table": table,
        "units": len(units),
        "users_per_unit": users,
        "seeds": seeds,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for row in table:
        print(
            f"penalty={row['penalty']:<5} repeat_share={row['repeat_share']:.4f} "
            f"mean_regret={row['mean_regret']:.4f}"
        )
    print(f"chosen_penalty={chosen}")


if __name__ == "__main__":
    app()
