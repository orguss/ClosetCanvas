import argparse

from app.config import (
    DEFAULT_DATASET_FILENAME,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_REPO_ID,
    DEFAULT_SIZE_MODEL,
    HF_TOKEN,
)
from app.services.pipeline import run_pipeline


def cli():
    parser = argparse.ArgumentParser(
        description="OCR + standardize size charts for N dataset items, in batches."
    )
    parser.add_argument(
        "--total", type=int, default=20, help="Total number of items to process"
    )
    parser.add_argument(
        "--batch-size", type=int, default=10, help="Items to process per batch"
    )
    parser.add_argument(
        "--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repo id"
    )
    parser.add_argument(
        "--filename", default=DEFAULT_DATASET_FILENAME, help="Dataset file in the repo"
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Where to save results (saved incrementally after each batch)",
    )
    parser.add_argument("--token", default=HF_TOKEN, help="Optional HF token")
    parser.add_argument(
        "--parser-model",
        default=DEFAULT_SIZE_MODEL,
        help="litellm model string for size standardization",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Start clean, discarding any existing data in --output instead of merging into it",
    )
    args = parser.parse_args()

    run_pipeline(
        total_items=args.total,
        batch_size=args.batch_size,
        repo_id=args.repo_id,
        filename=args.filename,
        output=args.output,
        token=args.token,
        parser_model=args.parser_model,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    cli()
