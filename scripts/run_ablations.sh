#!/usr/bin/env bash
# Run every configs/ablation/*.yaml sequentially with the same runner and seeds.
# Usage: scripts/run_ablations.sh [workers]
set -euo pipefail
workers="${1:-16}"
for config in configs/ablation/*.yaml; do
  echo "== ${config}"
  uv run --locked python scripts/run_benchmark.py "${config}" --out results/ablation --workers "${workers}"
done
