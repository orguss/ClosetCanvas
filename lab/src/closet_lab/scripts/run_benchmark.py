"""Run the paired policy benchmark from a YAML config and write ignored results."""

# ruff: noqa: E402  (env vars must be set before NumPy is imported; see below)

from __future__ import annotations

# Pin BLAS to one thread per process before NumPy loads. With one process per
# core, multi-threaded BLAS oversubscribes the machine (load ~120 on 20 cores).
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from closet_lab.evaluation.application.benchmark import (
    BenchmarkConfig,
    manifest,
    run_benchmark,
    summarize,
)
from closet_pipeline.catalog_files import load_catalog
from closet_shared.catalog import ProductCatalog

DEFAULT_CATALOG = Path("data/embeddings/embeddinggemma2_1k_v1")
DEFAULT_OUT = Path("results")


def git_sha() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    sha = completed.stdout.strip() or "unknown"
    # HEAD alone does not describe uncommitted code; mark dirty trees so results are traceable.
    status = subprocess.run(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            "shared",
            "site/src",
            "pipeline/src",
            "lab",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if status.stdout.strip():
        sha += "-dirty"
    return sha


def write_run(
    catalog: ProductCatalog,
    config: BenchmarkConfig,
    out_dir: Path,
    catalog_dir: Path,
    *,
    workers: int,
) -> Path:
    def report(done: int, total: int) -> None:
        if done % max(1, total // 50) == 0 or done == total:
            print(f"progress {done}/{total} tasks", file=sys.stderr, flush=True)

    result = run_benchmark(catalog, config, workers=workers, progress=report)
    summary = summarize(result)
    run_dir = out_dir / f"benchmark-{config.digest()[:12]}"
    run_dir.mkdir(parents=True, exist_ok=True)

    arrays = {
        f"{policy}__{persona}__{metric}": values
        for (policy, persona), metrics in result.rounds_metrics.items()
        for metric, values in metrics.items()
    }
    np.savez_compressed(run_dir / "rounds.npz", **arrays)

    (run_dir / "manifest.json").write_text(
        json.dumps(
            manifest(
                config,
                git_sha=git_sha(),
                catalog_manifest=catalog_dir / "manifest.json",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="YAML benchmark config")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    args = parser.parse_args(argv)

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = BenchmarkConfig.from_mapping(raw)
    embeddings_file = (
        "product_embeddings_256.npy"
        if config.embedding_dimension == 256
        else "product_embeddings.npy"
    )
    catalog = load_catalog(args.catalog, embeddings_file=embeddings_file)
    run_dir = write_run(catalog, config, args.out, args.catalog, workers=args.workers)
    print(f"Wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
