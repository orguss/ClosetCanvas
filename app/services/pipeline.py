import concurrent.futures
import json
import logging
import math
import os
from collections.abc import Callable

from app.config import (
    DEFAULT_DATASET_FILENAME,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_REPO_ID,
    DEFAULT_SIZE_MODEL,
)
from app.services.dataset import (
    download_dataset_file,
    load_dataset_items,
    process_items,
)
from app.services.size_standardizer import (
    is_excluded_from_failure_check,
    is_systemic_failure_outcome,
    process_size_charts,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]


def _append_results(output: str, new_results: list) -> None:
    """Append new_results to `output` as one JSON object per line.

    Appending (rather than re-reading and rewriting the whole file) makes each
    batch's save O(batch size) instead of O(total results so far), and a crash
    mid-write can only truncate the last unflushed line, never destroy
    previously saved runs.
    """
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "a", encoding="utf-8") as f:
        for row in new_results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_pipeline(
    total_items: int,
    batch_size: int,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_DATASET_FILENAME,
    output: str | None = DEFAULT_OUTPUT_PATH,
    token: str | None = None,
    parser_model: str = DEFAULT_SIZE_MODEL,
    overwrite: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> list:
    """Download up to `total_items` dataset items in batches of `batch_size`, run OCR on
    each batch's images, standardize the size charts, drop items with no usable size
    data, and (unless `output` is None) append each batch's results to `output` (as
    JSON-lines) as soon as its size standardization finishes - not just at the very end -
    so progress isn't lost. If given, `progress_callback(batch_num, total_batches)` is
    called after each batch finishes.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    logger.info("Loading dataset %s/%s ...", repo_id, filename)
    dataset_file = download_dataset_file(repo_id, filename, token)
    items = load_dataset_items(dataset_file, start=0, limit=total_items)
    total_batches = math.ceil(len(items) / batch_size) if items else 0
    logger.info(
        "Dataset ready at %s. Processing %d item(s) in %d batch(es) of %d.",
        dataset_file,
        len(items),
        total_batches,
        batch_size,
    )

    if output and overwrite and os.path.exists(output):
        os.remove(output)

    all_results = []
    all_outcomes = []

    def _finish_batch(batch_num: int, batch_output: tuple[list, list]) -> None:
        batch_results, batch_outcomes = batch_output
        logger.info(
            "[Batch %d/%d] size standardization done: %d usable item(s)",
            batch_num,
            total_batches,
            len(batch_results),
        )
        all_results.extend(batch_results)
        all_outcomes.extend(batch_outcomes)
        if output:
            _append_results(output, batch_results)
            logger.info(
                "[Batch %d/%d] appended %d item(s) to %s",
                batch_num,
                total_batches,
                len(batch_results),
                output,
            )
        if progress_callback:
            progress_callback(batch_num, total_batches)

    # OCR runs on the main thread batch by batch; each batch's size standardization
    # (the LLM call) is handed off to a background thread so it runs while the next
    # batch's OCR is already underway. Keeping only the *previous* batch's future (and
    # draining it before submitting the next) - rather than collecting every future and
    # draining them all at the end - is what makes the OCR/LLM overlap real and the
    # saves actually incremental instead of one big save after the whole run finishes.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as parser_pool:
        previous_batch = None  # (batch_num, future)

        for batch_start in range(0, len(items), batch_size):
            batch_items = items[batch_start : batch_start + batch_size]
            batch_num = batch_start // batch_size + 1

            logger.info(
                "[Batch %d/%d] running OCR on %d items",
                batch_num,
                total_batches,
                len(batch_items),
            )
            ocr_results = process_items(batch_items)
            logger.info(
                "[Batch %d/%d] OCR done, queued for size standardization (model: %s)",
                batch_num,
                total_batches,
                parser_model,
            )

            if previous_batch is not None:
                prev_batch_num, prev_future = previous_batch
                _finish_batch(prev_batch_num, prev_future.result())

            previous_batch = (
                batch_num,
                parser_pool.submit(process_size_charts, ocr_results, parser_model),
            )

        if previous_batch is not None:
            batch_num, future = previous_batch
            _finish_batch(batch_num, future.result())

    attempted_outcomes = [
        o for o in all_outcomes if not is_excluded_from_failure_check(o)
    ]
    if attempted_outcomes and all(
        is_systemic_failure_outcome(o) for o in attempted_outcomes
    ):
        raise RuntimeError(
            f"All {len(attempted_outcomes)} attempted item(s) failed with "
            "ocr_failed/llm_error - check OCR engine health and LLM "
            "connectivity/configuration (model=%r)" % parser_model
        )

    logger.info(
        "Pipeline finished: %d item(s) with usable size data out of %d requested.",
        len(all_results),
        len(items),
    )
    if output:
        logger.info("Saved %d item(s) to %s", len(all_results), output)
    return all_results
