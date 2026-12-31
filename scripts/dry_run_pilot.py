"""Dry run: check that the pilot analysis recovers a known effect.

Builds synthetic rounds and surveys with a known survey-score difference between arms,
runs ``analyze_pilot.analyse``, and reports whether the 95% CI covers the true value.
No real user data is involved.

Run: uv run --locked python scripts/dry_run_pilot.py --true-effect 0.5 --sessions 60
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import typer

# Running a script puts its own directory on sys.path, so this sibling import works.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pilot as analysis  # noqa: E402

app = typer.Typer(add_completion=False)


def synthetic_records(
    true_effect: float, sessions: int, seed: int
) -> tuple[list[dict], list[dict]]:
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    rng = np.random.default_rng(seed)
    rounds, surveys = [], []
    for index in range(sessions):
        arm = "learned" if index % 2 == 0 else "random"
        score = int(
            np.clip(
                np.round(
                    3.0 + (true_effect if arm == "learned" else 0.0) + rng.normal(0, 1)
                ),
                1,
                5,
            )
        )
        surveys.append({"score": score, "arm": arm, "timestamp": timestamp})
        for number in range(1, 4):
            rounds.append(
                {
                    "session_id": f"s{index:04d}",
                    "arm": arm,
                    "round": number,
                    "displayed_product_ids": ["a", "b", "c", "d", "e"],
                    "ranked_product_ids": ["a", "b", "c", "d", "e"],
                    "no_change": number >= 2,
                    "display_order": "model",
                    "timestamp": timestamp,
                }
            )
    return rounds, surveys


@app.command()
def main(
    true_effect: float = 0.5,
    sessions: int = 60,
    seed: int = 7,
) -> None:
    result = analysis.analyse(*synthetic_records(true_effect, sessions, seed))

    survey = next(c for c in result["comparisons"] if c["outcome"] == "survey_score")
    covered = survey["ci_low"] <= true_effect <= survey["ci_high"]
    print(
        json.dumps(
            {
                "true_effect": true_effect,
                "estimate": survey["difference"],
                "ci": [survey["ci_low"], survey["ci_high"]],
                "covered": covered,
            },
            indent=2,
        )
    )
    if not covered:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
