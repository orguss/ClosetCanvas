"""Find clothing size-chart images with PaddleOCR only (no classifier model).

Every image of every item is downloaded and OCR'd. An image is kept as a size chart
when its text passes the strictness thresholds (``--preset`` / ``--min-*``). Each
kept image is saved as ``<out>/size_charts/<parent_asin>_<position>.jpg`` where
position is the image's index in the item's ``images`` list (0 = main photo).

``<out>/results.csv`` has one row per processed image (chart or not) with the OCR
text and the verdict, so runs are resumable and the strictness can be changed later
(``--reclassify``) without redoing OCR. ``<out>/charts.csv`` lists only the charts, one row per image,
for joining back onto the parquet by ``parent_asin``.

Paddle can segfault natively on some images. The image being OCR'd is recorded in
``.inflight``; if the process dies, the next run logs it in ``bad_images.txt`` and
skips it. Run under a retry loop for long jobs.
"""

import argparse
import csv
import io
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from closet_pipeline.sizing.adapters.dataset import (
    download_dataset_file,
    load_dataset_items,
)
from closet_pipeline.sizing.adapters.ocr import extract_text_from_image
from closet_pipeline.sizing.application.settings import require_hf_token, settings

SIZE_TOKEN = re.compile(
    r"\b(?:xxs|xs|s|m|l|xl|xxl|xxxl|[2-6]xl|small|medium|large|one size)\b", re.I
)
MEASURE_WORD = re.compile(
    r"\b(?:size|bust|chest|waist|hip|hips|shoulder|sleeve|length|inseam|thigh|"
    r"cm|inch|inches|measurement|measurements)\b",
    re.I,
)
# "us" and "in" are also ordinary English ("contact us", "made in"), so these count
# only in the form a chart prints them: a size system in capitals, and "in" as a unit
# after a number or in parentheses.
SIZE_SYSTEM = re.compile(r"\b(?:US|UK|EU)\b")
INCH_UNIT = re.compile(r"(?<=\d)\s?in\b|\(in\)", re.I)
# Shoe, jewelry and watch tables look like clothing charts but are out of scope.
NON_CLOTHING = re.compile(
    r"\b(?:shoes?|footwear|sneakers?|boots?|eyelets?|shoelaces?|insoles?|"
    r"width guide|foot length|foot|feet|instep|rings?|bracelets?|necklaces?|"
    r"earrings?|watch(?:es)?)\b",
    re.I,
)
CSV_FIELDS = [
    "parent_asin", "position", "url", "is_chart", "sizes", "measures", "numbers", "ocr_text",
]  # fmt: skip
# Strictness presets: (min distinct size labels, min measurement words, min numbers).
PRESETS = {"loose": (0, 3, 12), "strict": (3, 3, 12)}


def score_text(text: str) -> tuple[int, int, int]:
    sizes = {m.group(0).lower() for m in SIZE_TOKEN.finditer(text)}
    measures = {m.group(0).lower() for m in MEASURE_WORD.finditer(text)}
    measures.update(m.group(0).lower() for m in SIZE_SYSTEM.finditer(text))
    if INCH_UNIT.search(text):
        measures.add("in")
    numbers = len(re.findall(r"\d+(?:\.\d+)?", text))
    return len(sizes), len(measures), numbers


def is_chart(text: str, args: argparse.Namespace) -> bool:
    sizes, measures, numbers = score_text(text)
    if not args.include_non_clothing and NON_CLOTHING.search(text):
        return False
    return (
        sizes >= args.min_sizes
        and measures >= args.min_measures
        and numbers >= args.min_numbers
    )


def ocr_array(image: Image.Image, max_side: int = 1600) -> np.ndarray:
    """Downscale very large images; they can crash the native Paddle runtime.

    PaddleX treats an ndarray as BGR, the order it decodes paths and URLs in
    (``paddlex/inference/common/reader/image_reader.py``, ``ReadImage.read``), so the
    RGB channels are reversed.
    """
    image = image.copy()
    image.thumbnail((max_side, max_side))
    return np.ascontiguousarray(np.array(image)[:, :, ::-1])


def download(url: str) -> Image.Image | None:
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=20) as response:
            return Image.open(io.BytesIO(response.read())).convert("RGB")
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("data/size_charts"))
    parser.add_argument("--start", type=int, default=0, help="First item index.")
    parser.add_argument("--limit", type=int, default=500, help="Items to scan.")
    parser.add_argument("--workers", type=int, default=8, help="Download threads.")
    parser.add_argument(
        "--skip-main",
        action="store_true",
        help="Don't OCR the first (main) image of each item; saves time, rarely a chart.",
    )
    strict = parser.add_argument_group(
        "strictness (how text must look to count as a chart)"
    )
    strict.add_argument(
        "--preset",
        choices=PRESETS,
        default="loose",
        help="loose: 3+ measurement words, 12+ numbers (also keeps numeric/age tables). "
        "strict: additionally 3+ size labels like S/M/L. Default: loose.",
    )
    strict.add_argument(
        "--min-sizes", type=int, help="Override: min distinct size labels."
    )
    strict.add_argument(
        "--min-measures", type=int, help="Override: min measurement words."
    )
    strict.add_argument(
        "--min-numbers", type=int, help="Override: min numbers in the text."
    )
    strict.add_argument(
        "--include-non-clothing",
        action="store_true",
        help="Also keep tables mentioning shoes, feet, rings, watches, etc.",
    )
    parser.add_argument(
        "--reclassify",
        action="store_true",
        help="Re-apply the current strictness to the stored OCR text in results.csv: "
        "downloads newly accepted images and moves no-longer-accepted ones to "
        "<out>/rejected/. No OCR.",
    )
    args = parser.parse_args()
    sizes, measures, numbers = PRESETS[args.preset]
    args.min_sizes = sizes if args.min_sizes is None else args.min_sizes
    args.min_measures = measures if args.min_measures is None else args.min_measures
    args.min_numbers = numbers if args.min_numbers is None else args.min_numbers
    return args


def write_charts_csv(out: Path, rows: list[dict[str, str]]) -> None:
    with (out / "charts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(r for r in rows if r["is_chart"] == "True")


def reclassify(out: Path, args: argparse.Namespace) -> None:
    chart_dir, rejected_dir = out / "size_charts", out / "rejected"
    with (out / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fetched = moved = failed = 0
    for row in rows:
        row["sizes"], row["measures"], row["numbers"] = score_text(row["ocr_text"])
        row["is_chart"] = str(is_chart(row["ocr_text"], args))
        name = f"{row['parent_asin']}_{row['position']}.jpg"
        kept, rejected = chart_dir / name, rejected_dir / name
        if row["is_chart"] == "True":
            if rejected.exists():
                kept.parent.mkdir(parents=True, exist_ok=True)
                rejected.replace(kept)
            elif not kept.exists():
                image = download(row["url"])
                if image is None:
                    failed += 1
                    continue
                kept.parent.mkdir(parents=True, exist_ok=True)
                image.save(kept, quality=92)
                fetched += 1
        elif kept.exists():
            rejected_dir.mkdir(exist_ok=True)
            kept.replace(rejected)
            moved += 1
    with (out / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_charts_csv(out, rows)
    total = sum(r["is_chart"] == "True" for r in rows)
    print(f"{total} charts in {len(rows)} images")
    print(f"{fetched} downloaded, {moved} moved to {rejected_dir}, {failed} failed")


def main() -> None:
    args = parse_args()
    if args.reclassify:
        reclassify(args.out, args)
        return
    chart_dir = args.out / "size_charts"
    chart_dir.mkdir(parents=True, exist_ok=True)

    path = download_dataset_file(
        settings.dataset_repo_id, settings.dataset_filename, require_hf_token()
    )
    items = load_dataset_items(path, start=args.start, limit=args.limit)
    print(f"Scanning {len(items)} items")

    jobs: list[tuple[str, str, str]] = []
    for item in items:
        asin = item.get("parent_asin")
        if not asin:
            continue
        for index, image in enumerate(item.get("images") or []):
            if index == 0 and args.skip_main:
                continue
            url = image.get("hi_res") or image.get("large") or image.get("thumb")
            if url:
                jobs.append((asin, str(index), url))

    results = args.out / "results.csv"
    done: set[tuple[str, str]] = set()
    if results.exists():  # Resume after an interrupted run (Paddle can segfault).
        with results.open(encoding="utf-8", newline="") as handle:
            done.update(
                (r["parent_asin"], r["position"]) for r in csv.DictReader(handle)
            )
    inflight, bad_file = args.out / ".inflight", args.out / "bad_images.txt"
    if inflight.exists():
        with bad_file.open("a", encoding="utf-8") as handle:
            handle.write(inflight.read_text(encoding="utf-8").strip() + "\n")
        inflight.unlink()
    if bad_file.exists():
        for line in bad_file.read_text(encoding="utf-8").splitlines():
            asin, _, position = line.partition(" ")
            done.add((asin, position))
    pending = [job for job in jobs if (job[0], job[1]) not in done]
    print(f"{len(done)} images already done, {len(pending)} to go")

    is_new = not results.exists()
    found = 0
    with (
        results.open("a", newline="", encoding="utf-8") as handle,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(CSV_FIELDS)
            handle.flush()
        for offset in range(0, len(pending), 64):
            chunk = pending[offset : offset + 64]
            downloaded = pool.map(lambda job: download(job[2]), chunk)
            for (asin, position, url), image in zip(chunk, downloaded, strict=True):
                if image is None:
                    continue  # Not recorded, so a later run retries it.
                inflight.write_text(f"{asin} {position}", encoding="utf-8")
                try:
                    text = extract_text_from_image(ocr_array(image))
                finally:
                    inflight.unlink()
                if text is None:
                    continue  # OCR raised; not recorded, so a later run retries it.
                chart = is_chart(text, args)
                if chart:
                    image.save(chart_dir / f"{asin}_{position}.jpg", quality=92)
                    found += 1
                writer.writerow([asin, position, url, chart, *score_text(text), text])
                handle.flush()

    # Rebuild charts.csv from the full results so it covers resumed runs too.
    with results.open(encoding="utf-8", newline="") as handle:
        write_charts_csv(args.out, list(csv.DictReader(handle)))
    print(f"Saved {found} new size-chart images to {chart_dir}")
    print(f"Results: {results}; charts only: {args.out / 'charts.csv'}")


if __name__ == "__main__":
    main()
