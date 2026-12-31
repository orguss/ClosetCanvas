"""The size-extraction command (closet_pipeline.cli)."""

import logging
from typing import Annotated

import typer
from tqdm import tqdm

from closet_pipeline.sizing.adapters.schemas import SizeExtractionParams
from closet_pipeline.sizing.application.settings import (
    DEFAULT_DATASET_FILENAME,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_REPO_ID,
    DEFAULT_SIZE_MODEL,
    require_hf_token,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

_defaults = SizeExtractionParams()


def size_extraction(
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
    """OCR + standardize size charts for N dataset items, in batches."""
    # Imported here because it needs the `sizing` extra, which other commands do not.
    from closet_pipeline.sizing.application.pipeline import run_pipeline

    token = require_hf_token()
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
            token=token,
            parser_model=parser_model,
            overwrite=overwrite,
            progress_callback=on_progress,
        )
    finally:
        bar.close()
