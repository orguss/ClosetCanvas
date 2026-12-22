"""Run the synthetic-user profiles against a catalog directory."""

import json
from dataclasses import asdict

import typer

from closet_canvas.catalog import (
    DEFAULT_EMBEDDINGS_FILE,
    load_catalog,
)
from closet_canvas.evaluation.application.experiment import (
    DEFAULT_CANDIDATE_POOL,
    DEFAULT_EXPLORATION,
    DEFAULT_POLICY,
    DEFAULT_ROUNDS,
    DEFAULT_SEED,
    DEFAULT_SLATE_SIZE,
    DEFAULT_USERS,
    run_experiment,
)
from closet_canvas.kernel import validate_path

app = typer.Typer(add_completion=False)


@app.command()
def main(
    catalog: str,
    users: int = DEFAULT_USERS,
    rounds: int = DEFAULT_ROUNDS,
    policy: str = DEFAULT_POLICY,
    slate_size: int = DEFAULT_SLATE_SIZE,
    candidate_pool: int = DEFAULT_CANDIDATE_POOL,
    exploration: float = DEFAULT_EXPLORATION,
    seed: int = DEFAULT_SEED,
    embeddings: str = DEFAULT_EMBEDDINGS_FILE,
    department: str | None = None,
    output: str | None = None,
) -> None:
    output_path = validate_path(output, "output") if output is not None else None
    results = run_experiment(
        load_catalog(catalog, embeddings_file=embeddings),
        users=users,
        rounds=rounds,
        policy=policy,
        slate_size=slate_size,
        candidate_pool=candidate_pool,
        exploration=exploration,
        seed=seed,
        department=department,
    )

    header = (
        f"{'profile':10} {'users':>5} {'rounds':>6} {'ndcg':>7} "
        f"{'tau':>6} {'recovery':>9} {'final':>7} {'updates':>8}"
    )
    print(header)
    for result in results:
        print(
            f"{result.profile:10} {result.users:5d} {result.rounds:6d} "
            f"{result.mean_ndcg:7.3f} {result.mean_tau:6.3f} "
            f"{result.mean_recovery:9.3f} {result.final_recovery:7.3f} "
            f"{result.interaction_count:8d}"
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps([asdict(result) for result in results], indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    app()
