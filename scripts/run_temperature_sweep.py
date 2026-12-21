"""Serving-temperature sweep under gate S0 (benchmark protocol, amendment 4).

Pre-registered rule, fixed before any run: over the grid, choose the largest tau whose
paired round-30 regret is within 0.3 of tau = 0 (point estimate) and whose paired
round-30 anchor retention is not lower than at tau = 0 (point estimate). If none
qualifies, the smallest positive grid value is reported and the owner must decide.

Same users, seeds and onboarding as the primary configuration; only ``temperature``
and the single policy (BT-UCB, the learned arm) change.

Run: uv run --locked python scripts/run_temperature_sweep.py data/embeddings/embeddinggemma2_1k_v1 --config-path configs/benchmark-drift.yaml
"""

# ruff: noqa: E402  (env vars must be set before NumPy is imported)

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import typer
import yaml

from closet_canvas.catalog import load_catalog
from closet_canvas.evaluation.application.benchmark import (
    BenchmarkConfig,
    run_benchmark,
)
from closet_canvas.evaluation.domain.statistics import (
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
)

app = typer.Typer(add_completion=False)
GRID = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
REGRET_TOLERANCE = 0.3
POLICY = "btucb"


def _round_values(result, metric: str, primary: int) -> np.ndarray:
    """Pool units across personas at the primary round: shape (personas * units,)."""
    return np.concatenate(
        [
            result.rounds_metrics[(POLICY, persona)][metric][:, primary - 1]
            for persona in result.config.personas
        ]
    )


@app.command()
def main(
    catalog_dir: Path,
    config_path: Path = Path("configs/benchmark-drift.yaml"),
    output: Path = Path("docs/results/temperature-sweep/summary.json"),
    workers: int = 8,
) -> None:
    base = BenchmarkConfig.from_mapping(yaml.safe_load(config_path.read_text()))
    if not base.onboard:
        raise typer.BadParameter(
            "S0 uses onboarding on; set onboard: true in the config."
        )
    catalog = load_catalog(catalog_dir)

    runs = {
        tau: run_benchmark(
            catalog,
            replace(base, temperature=tau, policies=(POLICY,)),
            workers=workers,
        )
        for tau in GRID
    }
    primary = base.primary_round or base.rounds
    baseline_regret = _round_values(runs[0.0], "regret", primary)
    baseline_retention = _round_values(runs[0.0], "anchor_retention", primary)

    rng = np.random.default_rng(base.bootstrap_seed)
    rows = []
    raw_p = []
    for tau in GRID[1:]:
        regret = _round_values(runs[tau], "regret", primary)
        retention = _round_values(runs[tau], "anchor_retention", primary)
        regret_diff = regret - baseline_regret
        retention_diff = retention - baseline_retention
        mean_regret, low, high = paired_bootstrap_ci(
            regret_diff, rng=rng, n_resamples=base.bootstrap_resamples
        )
        p_value = paired_bootstrap_pvalue(
            regret_diff, rng=rng, n_resamples=base.bootstrap_resamples
        )
        raw_p.append(p_value)
        rows.append(
            {
                "tau": tau,
                "regret_diff_mean": mean_regret,
                "regret_diff_ci": [low, high],
                "retention_diff_mean": float(retention_diff.mean()),
                "within_regret_tolerance": bool(abs(mean_regret) <= REGRET_TOLERANCE),
                "retention_not_lower": bool(retention_diff.mean() >= 0.0),
                "p_raw": p_value,
            }
        )
    for row, adjusted in zip(rows, holm_adjust(raw_p), strict=True):
        row["p_holm"] = float(adjusted)

    qualifying = [
        row["tau"]
        for row in rows
        if row["within_regret_tolerance"] and row["retention_not_lower"]
    ]
    chosen = max(qualifying) if qualifying else GRID[1]
    summary = {
        "rule": (
            "largest tau with |regret diff| <= 0.3 and retention diff >= 0 "
            "versus tau = 0 at the primary round; else smallest positive grid value "
            "(owner decision)"
        ),
        "grid": list(GRID),
        "primary_round": primary,
        "units": int(baseline_regret.size),
        "qualifying": qualifying,
        "chosen_temperature": chosen,
        "owner_decision_needed": not qualifying,
        "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"chosen_temperature={chosen} qualifying={qualifying}")


if __name__ == "__main__":
    app()
