import concurrent.futures
import json
import math
import os

from app.config import DEFAULT_DATASET_FILENAME, DEFAULT_REPO_ID, DEFAULT_SIZE_MODEL
from app.services.dataset import download_dataset_file, load_dataset_items, process_items
from app.services.size_standardizer import process_size_charts


def run_pipeline(
    total_items: int,
    batch_size: int,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_DATASET_FILENAME,
    output: str | None = None,
    token: str | None = None,
    parser_model: str = DEFAULT_SIZE_MODEL,
    overwrite: bool = False,
) -> list:
    """Download `total_items` dataset items in batches of `batch_size`, run OCR on each
    batch's images, standardize the size charts, drop items with no usable size data,
    and (optionally) save the combined result to `output`.
    """
    total_batches = math.ceil(total_items / batch_size)
    print(f"Loading dataset {repo_id}/{filename} ...")
    dataset_file = download_dataset_file(repo_id, filename, token)
    print(f"Dataset ready at {dataset_file}. Processing up to {total_items} items in {total_batches} batch(es) of {batch_size}.")

    all_results = []
    pending_futures = []

    # OCR runs on the main thread batch by batch; each batch's size standardization
    # (the LLM call) is handed off to a background thread so it runs while the next
    # batch's OCR is already underway, instead of waiting for it to finish first.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as parser_pool:
        for batch_start in range(0, total_items, batch_size):
            batch_count = min(batch_size, total_items - batch_start)
            items = load_dataset_items(dataset_file, start=batch_start, limit=batch_count)
            if not items:
                print("No more items in the dataset; stopping early.")
                break

            batch_num = batch_start // batch_size + 1
            print(f"[Batch {batch_num}/{total_batches}] running OCR on {len(items)} items")
            ocr_results = process_items(items, desc=f"Batch {batch_num}/{total_batches} - OCR")

            print(f"[Batch {batch_num}/{total_batches}] OCR done, queued for size standardization (model: {parser_model})")
            pending_futures.append(
                parser_pool.submit(
                    process_size_charts,
                    ocr_results,
                    parser_model,
                    f"Batch {batch_num}/{total_batches} - standardizing sizes",
                )
            )

        for batch_num, future in enumerate(pending_futures, start=1):
            batch_results = future.result()
            print(f"[Batch {batch_num}/{total_batches}] size standardization done: {len(batch_results)} usable item(s)")
            all_results.extend(batch_results)

    print(f"Pipeline finished: {len(all_results)} item(s) with usable size data out of {total_items} requested.")

    if not output:
        return all_results

    existing_results = []
    if not overwrite and os.path.exists(output):
        with open(output, "r", encoding="utf-8") as f:
            existing_results = json.load(f)

    merged_by_asin = {row.get("parent_asin"): row for row in existing_results}
    for row in all_results:
        merged_by_asin[row.get("parent_asin")] = row
    merged_results = list(merged_by_asin.values())

    with open(output, "w", encoding="utf-8") as f:
        json.dump(merged_results, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(merged_results)} fully processed items to {output} ({len(all_results)} new/updated this run)")
    return merged_results
