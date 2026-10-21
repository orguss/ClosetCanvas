"""Expose the batch size-extraction pipeline through a Typer command-line interface."""

import logging
from typing import Annotated

import typer
from tqdm import tqdm

from app.config import DEFAULT_OUTPUT_PATH, HF_TOKEN
from app.schemas import SizeExtractionParams
from app.services.pipeline import run_pipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

app = typer.Typer(
    add_completion=False,
    help="OCR + standardize size charts for N dataset items, in batches.",
)

_defaults = SizeExtractionParams()


@app.command()
def main(
    total: Annotated[
        int,
        typer.Option(help=SizeExtractionParams.model_fields["total"].description),
    ] = _defaults.total,
    batch_size: Annotated[
        int,
        typer.Option(help=SizeExtractionParams.model_fields["batch_size"].description),
    ] = _defaults.batch_size,
    repo_id: Annotated[
        str, typer.Option(help=SizeExtractionParams.model_fields["repo_id"].description)
    ] = _defaults.repo_id,
    filename: Annotated[
        str,
        typer.Option(help=SizeExtractionParams.model_fields["filename"].description),
    ] = _defaults.filename,
    parser_model: Annotated[
        str, typer.Option(help=SizeExtractionParams.model_fields["model"].description)
    ] = _defaults.model,
    output: Annotated[
        str,
        typer.Option(
            help="Where to append results, as JSON-lines (appended incrementally after each batch)"
        ),
    ] = DEFAULT_OUTPUT_PATH,
    embedding_graph_output: Annotated[
        str | None,
        typer.Option(
            help="Optional PNG path for a PCA graph after the pipeline finishes"
        ),
    ] = "results/embedding-map.png",
    embedding_graph_max_labels: Annotated[
        int,
        typer.Option(help="Maximum product labels to draw on the embedding graph"),
    ] = 100,
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Start clean, discarding any existing data in --output instead of appending to it"
        ),
    ] = False,
):
    params = SizeExtractionParams(
        total=total,
        batch_size=batch_size,
        repo_id=repo_id,
        filename=filename,
        model=parser_model,
    )

    bar = tqdm(total=None, desc="Batches", unit="batch")

    def on_progress(_batch: int, total_batches: int) -> None:
        if bar.total != total_batches:
            bar.total = total_batches
        bar.update(1)

    try:
        run_pipeline(
            total_items=params.total,
            batch_size=params.batch_size,
            repo_id=params.repo_id,
            filename=params.filename,
            output=output,
            token=HF_TOKEN,
            parser_model=params.model,
            embedding_dimensions=params.embedding_dimensions,
            embedding_timeout=params.embedding_timeout,
            embedding_graph_output=embedding_graph_output,
            embedding_graph_max_labels=embedding_graph_max_labels,
            overwrite=overwrite,
            progress_callback=on_progress,
        )
    finally:
        bar.close()


def cli():
    app()


if __name__ == "__main__":
    cli()
