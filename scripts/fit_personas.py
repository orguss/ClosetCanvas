"""Fit simulated-user anchors from real interactions and report their coherence."""

import json
from dataclasses import asdict

import polars as pl
import typer

from closet_canvas.catalog import (
    DEFAULT_EMBEDDINGS_FILE,
    load_catalog,
)
from closet_canvas.evaluation.application.calibration import (
    DEFAULT_CENTER,
    DEFAULT_MIN_ITEMS,
    DEFAULT_MIN_RATING,
    fit_calibration,
    summarize,
)
from closet_canvas.kernel import validate_path

app = typer.Typer(add_completion=False)


@app.command()
def main(
    catalog: str,
    interactions: str,
    min_items: int = DEFAULT_MIN_ITEMS,
    min_rating: float = DEFAULT_MIN_RATING,
    center: bool = DEFAULT_CENTER,
    embeddings: str = DEFAULT_EMBEDDINGS_FILE,
    output: str | None = None,
) -> None:
    interactions_path = validate_path(interactions, "interactions")
    output_path = validate_path(output, "output") if output is not None else None
    interactions_df = pl.read_parquet(interactions_path)
    calibration = fit_calibration(
        load_catalog(catalog, embeddings_file=embeddings),
        interactions_df,
        min_items=min_items,
        min_rating=min_rating,
        center=center,
    )
    summary = {
        "min_items": min_items,
        "min_rating": min_rating,
        "centered": center,
        **summarize(calibration),
    }
    print(json.dumps(summary, indent=2))

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "offset": calibration.offset,
                    "users": [asdict(user) for user in calibration.users],
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    app()
