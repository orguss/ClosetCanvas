"""Score product images from the parquet with a trained size-chart classifier.

Measures download and inference speed separately and saves the images needed to audit
accuracy with ``check_scored_images.py``: every flagged image, a band of near-threshold
images, and a random sample of clearly-negative images. Use items the model never
trained on (``--start`` beyond the training slice).
"""

import argparse
import csv
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from scripts.build_size_chart_dataset import download
from transformers import AutoImageProcessor, AutoModelForImageClassification

from app.config import settings
from app.services.dataset import download_dataset_file, load_dataset_items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/size-chart-swin"))
    parser.add_argument("--out", type=Path, default=Path("data/score5000"))
    parser.add_argument("--start", type=int, default=1100)
    parser.add_argument("--items", type=int, default=1500, help="Items to draw from.")
    parser.add_argument("--target-images", type=int, default=5000)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--band-low", type=float, default=0.02)
    parser.add_argument("--band-max", type=int, default=200)
    parser.add_argument("--low-sample", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in ("flagged", "borderline", "low"):
        (args.out / name).mkdir(parents=True, exist_ok=True)

    path = download_dataset_file(
        settings.dataset_repo_id, settings.dataset_filename, settings.hf_token
    )
    items = load_dataset_items(path, start=args.start, limit=args.items)
    jobs: list[tuple[str, str, str]] = []
    for item in items:
        asin = item.get("parent_asin")
        for index, image in enumerate(item.get("images") or []):
            url = image.get("hi_res") or image.get("large") or image.get("thumb")
            if asin and url:
                jobs.append((asin, "main" if index == 0 else str(index), url))
        if len(jobs) >= args.target_images:
            break
    jobs = jobs[: args.target_images]
    print(f"{len(jobs)} images from items starting at {args.start}")

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForImageClassification.from_pretrained(args.model).eval()
    rng = random.Random(args.seed)

    download_s = infer_s = 0.0
    scored = failed = flagged = borderline = low = 0
    rows = []
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for offset in range(0, len(jobs), 256):
            chunk = jobs[offset : offset + 256]
            t0 = time.perf_counter()
            images: list[Image.Image | None] = list(
                pool.map(lambda job: download(job[2]), chunk)
            )
            download_s += time.perf_counter() - t0

            good = [(job, img) for job, img in zip(chunk, images, strict=True) if img]
            failed += len(chunk) - len(good)
            for start in range(0, len(good), args.batch_size):
                batch = good[start : start + args.batch_size]
                t0 = time.perf_counter()
                with torch.inference_mode():
                    inputs = processor(
                        images=[img for _, img in batch], return_tensors="pt"
                    )
                    probs = model(**inputs).logits.softmax(dim=-1)[:, 1].tolist()
                infer_s += time.perf_counter() - t0

                for ((asin, position, url), img), prob in zip(
                    batch, probs, strict=True
                ):
                    scored += 1
                    folder = None
                    if prob >= args.threshold:
                        folder, flagged = "flagged", flagged + 1
                    elif prob >= args.band_low and borderline < args.band_max:
                        folder, borderline = "borderline", borderline + 1
                    elif (
                        prob < args.band_low
                        and low < args.low_sample
                        and rng.random() < 0.08
                    ):
                        folder, low = "low", low + 1
                    saved = ""
                    if folder:
                        saved = f"{folder}/{asin}_{position}.jpg"
                        img.save(args.out / saved, quality=92)
                    rows.append([asin, position, url, f"{prob:.5f}", saved])
            print(f"  {scored} scored, {flagged} flagged", flush=True)
    wall = time.perf_counter() - wall_start

    with (args.out / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["asin", "position", "url", "prob", "file"])
        writer.writerows(rows)

    print(f"scored={scored} failed_downloads={failed} flagged={flagged}")
    print(f"download: {download_s:.0f}s ({scored / max(download_s, 1e-9):.1f} img/s)")
    print(f"inference: {infer_s:.0f}s ({scored / max(infer_s, 1e-9):.1f} img/s, CPU)")
    print(f"end-to-end: {wall:.0f}s ({scored / wall:.1f} img/s)")


if __name__ == "__main__":
    main()
