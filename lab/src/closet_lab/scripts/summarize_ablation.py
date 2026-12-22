"""Summarize ablation runs: mean cumulative regret per policy for each lab/configs/ablation point.

Each run directory is matched to its config by recomputing the config digest, so the table
does not depend on file names. Usage: uv run --locked python -m closet_lab.scripts.summarize_ablation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from closet_lab.evaluation.application.benchmark import BenchmarkConfig

POLICIES = ("random", "greedy", "linucb", "btucb")


def summarize(config_dir: Path, results_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for config_path in sorted(config_dir.glob("*.yaml")):
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config = BenchmarkConfig.from_mapping(raw)
        run_dir = results_dir / f"benchmark-{config.digest()[:12]}"
        if not run_dir.is_dir():
            rows.append({"point": config_path.stem, "status": "missing"})
            continue
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        regret: dict[str, list[float]] = {}
        for row in summary["policies"]:
            regret.setdefault(row["policy"], []).append(row["cumulative_regret_mean"])
        rows.append(
            {
                "point": config_path.stem,
                "status": "ok",
                **{
                    policy: sum(values) / len(values)
                    for policy, values in regret.items()
                    if policy in POLICIES
                },
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=Path("lab/configs/ablation"))
    parser.add_argument("--results", type=Path, default=Path("results/ablation"))
    args = parser.parse_args()

    header = f"{'point':<22}" + "".join(f"{policy:>10}" for policy in POLICIES)
    print(header)
    for row in summarize(args.configs, args.results):
        if row["status"] != "ok":
            print(f"{row['point']:<22} {row['status']}")
            continue
        cells = "".join(
            f"{row[policy]:>10.3f}" if policy in row else f"{'-':>10}"
            for policy in POLICIES
        )
        print(f"{row['point']:<22}{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
