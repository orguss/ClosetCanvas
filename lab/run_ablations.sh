#!/usr/bin/env bash
# Run every lab/configs/ablation/*.yaml sequentially with the same runner and seeds.
# Usage: lab/run_ablations.sh [workers]
set -euo pipefail
workers="${1:-16}"
for config in lab/configs/ablation/*.yaml; do
  echo "== ${config}"
  uv run --locked python -m closet_lab.scripts.run_benchmark "${config}" --out results/ablation --workers "${workers}"
done
