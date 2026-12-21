"""S1 sweep for the learner fixes R1 (prior), R2 (step cap), R3 (no-change weight).

Pre-registered in benchmark protocol amendment 5. Each factor varies alone against the
baseline on the same users and seeds. Serving temperature comes from the S0 result
(docs/results/temperature-sweep/summary.json); it is not chosen here.

Decision per variant and scenario (persona): primary = paired round-30 anchor retention
difference versus baseline, Holm-adjusted across all variant-scenario comparisons. A
variant passes a scenario if the primary difference is positive with p_holm < 0.05 and
the secondary (round-30 regret) difference is at most 0.3. A default changes only if a
variant passes in both scenarios (gate S1, step 4). This script reports; it changes nothing.

Run: uv run --locked python scripts/run_drift_sweep.py data/embeddings/embeddinggemma2_1k_v1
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
POLICY = "btucb"
NOISE_THRESHOLD = 0.3
VARIANTS: dict[str, dict[str, float]] = {
    "baseline": {},
    "prior_0.5": {"preference_prior_strength": 0.5},
    "prior_2.0": {"preference_prior_strength": 2.0},
    "max_step_0.05": {"preference_max_step": 0.05},
    "max_step_0.1": {"preference_max_step": 0.1},
    "no_change_0.5": {"preference_no_change_weight": 0.5},
    "no_change_0.0": {"preference_no_change_weight": 0.0},
}


def _at_round(result, persona: str, metric: str, primary: int) -> np.ndarray:
    return result.rounds_metrics[(POLICY, persona)][metric][:, primary - 1]


@app.command()
def main(
    catalog_dir: Path,
    config_path: Path = Path("configs/benchmark-drift.yaml"),
    temperature_summary: Path = Path("docs/results/temperature-sweep/summary.json"),
    output: Path = Path("docs/results/drift-sweep/summary.json"),
    workers: int = 8,
) -> None:
    if not temperature_summary.exists():
        raise typer.BadParameter(
            "run the S0 sweep first (scripts/run_temperature_sweep.py)"
        )
    s0 = json.loads(temperature_summary.read_text(encoding="utf-8"))
    base = BenchmarkConfig.from_mapping(yaml.safe_load(config_path.read_text()))
    if not base.onboard:
        raise typer.BadParameter(
            "S1 uses onboarding on; set onboard: true in the config."
        )
    catalog = load_catalog(catalog_dir)
    base = replace(
        base, policies=(POLICY,), temperature=float(s0["chosen_temperature"])
    )

    runs = {
        name: run_benchmark(catalog, replace(base, **overrides), workers=workers)
        for name, overrides in VARIANTS.items()
    }
    primary = base.primary_round or base.rounds
    rng = np.random.default_rng(base.bootstrap_seed)

    rows = []
    for name in VARIANTS:
        if name == "baseline":
            continue
        for persona in base.personas:
            retention_diff = _at_round(
                runs[name], persona, "anchor_retention", primary
            ) - (_at_round(runs["baseline"], persona, "anchor_retention", primary))
            regret_diff = _at_round(runs[name], persona, "regret", primary) - (
                _at_round(runs["baseline"], persona, "regret", primary)
            )
            mean, low, high = paired_bootstrap_ci(
                retention_diff, rng=rng, n_resamples=base.bootstrap_resamples
            )
            p_value = paired_bootstrap_pvalue(
                retention_diff, rng=rng, n_resamples=base.bootstrap_resamples
            )
            regret_mean = float(regret_diff.mean())
            rows.append(
                {
                    "variant": name,
                    "scenario": persona,
                    "retention_diff_mean": mean,
                    "retention_ci": [low, high],
                    "p_raw": p_value,
                    "regret_diff_mean": regret_mean,
                    "regret_within_noise": bool(regret_mean <= NOISE_THRESHOLD),
                }
            )

    for row, adjusted in zip(
        rows, holm_adjust([row["p_raw"] for row in rows]), strict=True
    ):
        row["p_holm"] = float(adjusted)
        row["passes_scenario"] = bool(
            row["retention_diff_mean"] > 0.0
            and row["p_holm"] < 0.05
            and row["regret_within_noise"]
        )

    passing_everywhere = [
        variant
        for variant in VARIANTS
        if variant != "baseline"
        and all(row["passes_scenario"] for row in rows if row["variant"] == variant)
    ]
    summary = {
        "rule": "see scripts/run_drift_sweep.py and benchmark protocol amendment 5",
        "temperature": base.temperature,
        "primary_round": primary,
        "units_per_persona": base.users_per_persona * len(base.seeds),
        "rows": rows,
        "variants_passing_all_scenarios": passing_everywhere,
        "default_change_allowed": bool(passing_everywhere),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"variants_passing_all_scenarios={passing_everywhere}")


if __name__ == "__main__":
    app()
