"""Extract keyword colour and garment features and report their accuracy.

Writes coverage and the colour distribution to ``--output-dir``. If ``--labels`` is
given (CSV with columns ``parent_asin,colour``, owner-labelled, kept under data/local),
it also writes ``accuracy.json`` with a bootstrap 95% CI. Without labels no accuracy
is reported.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import typer

from closet_canvas.rl_recommender.attributes import (
    ItemAttributes,
    accuracy,
    coverage,
    extract_attributes,
)

app = typer.Typer(add_completion=False)
BOOTSTRAP = 10_000


def read_labels(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"parent_asin", "colour"} <= set(rows[0]):
        raise typer.BadParameter("labels CSV needs columns parent_asin,colour")
    return {row["parent_asin"]: row["colour"].strip().lower() for row in rows}


def bootstrap_accuracy(predicted: list[str], labelled: list[str]) -> dict[str, float]:
    point = accuracy(predicted, labelled)
    hits = np.asarray([p == t for p, t in zip(predicted, labelled, strict=True)], float)
    rng = np.random.default_rng(0)
    draws = np.array(
        [hits[rng.integers(0, hits.size, hits.size)].mean() for _ in range(BOOTSTRAP)]
    )
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "accuracy": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "n": hits.size,
    }


@app.command()
def main(
    catalog: Path = Path(
        "data/embeddings/embeddinggemma2_1k_v1/product_catalog.parquet"
    ),
    output_dir: Path = Path("docs/results/attributes"),
    labels: Path | None = None,
) -> None:
    frame = pl.read_parquet(catalog)
    attributes: dict[str, ItemAttributes] = {
        row["parent_asin"]: extract_attributes(
            row["title"] or "", row["features_text"] or "", row["clothing_type"] or ""
        )
        for row in frame.select(
            ["parent_asin", "title", "features_text", "clothing_type"]
        ).iter_rows(named=True)
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    colours = Counter(a.colour for a in attributes.values())
    summary = {
        "items": len(attributes),
        "coverage": coverage(list(attributes.values())),
        "colour_counts": dict(colours.most_common()),
    }
    (output_dir / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")

    if labels is not None:
        labelled = read_labels(labels)
        shared = [asin for asin in labelled if asin in attributes]
        if not shared:
            raise typer.BadParameter("no labelled item matches the catalog")
        result = bootstrap_accuracy(
            [attributes[asin].colour for asin in shared],
            [labelled[asin] for asin in shared],
        )
        (output_dir / "accuracy.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
