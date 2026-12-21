"""Expose the batch size-extraction pipeline through a Typer command-line interface."""

import logging
from typing import Annotated

import typer
from tqdm import tqdm

from closet_canvas.sizing.adapters.schemas import SizeExtractionParams
from closet_canvas.sizing.application.pipeline import run_pipeline
from closet_canvas.sizing.application.settings import (
    DEFAULT_DATASET_FILENAME,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_REPO_ID,
    DEFAULT_SIZE_MODEL,
    HF_TOKEN,
)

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
        str, typer.Option(help="Hugging Face dataset repo id")
    ] = DEFAULT_REPO_ID,
    filename: Annotated[
        str, typer.Option(help="Dataset file within the repo")
    ] = DEFAULT_DATASET_FILENAME,
    parser_model: Annotated[
        str, typer.Option(help="litellm model string for size standardization")
    ] = DEFAULT_SIZE_MODEL,
    output: Annotated[
        str,
        typer.Option(
            help="Where to append results, as JSON-lines (appended incrementally after each batch)"
        ),
    ] = DEFAULT_OUTPUT_PATH,
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Start clean, discarding any existing data in --output instead of appending to it"
        ),
    ] = False,
):
    params = SizeExtractionParams(total=total, batch_size=batch_size)

    bar = tqdm(total=None, desc="Batches", unit="batch")

    def on_progress(_batch: int, total_batches: int) -> None:
        if bar.total != total_batches:
            bar.total = total_batches
        bar.update(1)

    try:
        run_pipeline(
            total_items=params.total,
            batch_size=params.batch_size,
            repo_id=repo_id,
            filename=filename,
            output=output,
            token=HF_TOKEN,
            parser_model=parser_model,
            overwrite=overwrite,
            progress_callback=on_progress,
        )
    finally:
        bar.close()


def cli():
    app()


if __name__ == "__main__":
    cli()
