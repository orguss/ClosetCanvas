"""Bootstrap a labeled size-chart dataset from the product parquet using OCR.

Writes ``<out>/size_chart`` and ``<out>/other`` (the layout expected by
``train_size_chart_classifier.py``) plus ``<out>/manifest.csv`` with the OCR text
behind every label so labels can be spot-checked by hand.

Weak labels (charts can sit at any position, so every image is considered):
  * non-main images: size_chart if the OCR text looks like a size table, other if
    it has essentially no size vocabulary, skipped when ambiguous.
  * main (first) image of an item: other, without OCR. Main photos are almost
    never charts.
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

from app.config import settings
from app.services.dataset import download_dataset_file, load_dataset_items
from app.services.ocr import extract_text_from_image

SIZE_TOKEN = re.compile(
    r"\b(?:xxs|xs|s|m|l|xl|xxl|xxxl|[2-6]xl|small|medium|large|one size)\b", re.I
)
# Tables for things that are not clothing (shoes, jewelry, watches) are excluded from
# training in both directions: neither a positive nor a clean negative, so the
# classifier isn't taught to separate look-alike tables by content it can't see.
NON_CLOTHING = re.compile(
    r"\b(?:shoes?|footwear|sneakers?|boots?|eyelets?|shoelaces?|insoles?|"
    r"width guide|foot length|rings?|bracelets?|necklaces?|earrings?|watch(?:es)?)\b",
    re.I,
)
MEASURE_WORD = re.compile(
    r"\b(?:size|bust|chest|waist|hip|hips|shoulder|sleeve|length|inseam|thigh|"
    r"cm|inch|inches|in|eu|us|uk|measurement|measurements)\b",
    re.I,
)


def score_text(text: str) -> tuple[int, int, int]:
    sizes = {m.group(0).lower() for m in SIZE_TOKEN.finditer(text)}
    measures = {m.group(0).lower() for m in MEASURE_WORD.finditer(text)}
    numbers = len(re.findall(r"\d+(?:\.\d+)?", text))
    return len(sizes), len(measures), numbers


def label_from_ocr(text: str) -> str | None:
    sizes, measures, numbers = score_text(text)
    if NON_CLOTHING.search(text) and measures > 0:
        return None  # Shoe/jewelry/watch size or dimension tables: clothing only.
    # A real chart lists several sizes next to many measurements.
    if sizes >= 3 and measures >= 3 and numbers >= 12:
        return "size_chart"
    if sizes <= 1 and measures == 0:
        return "other"
    return None


def relabel_manifest(out: Path) -> None:
    """Re-apply the current rules to stored OCR text, moving files; no OCR needed."""
    manifest = out / "manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    moved = 0
    for row in rows:
        if row["source"] == "main":
            continue
        new = label_from_ocr(row["ocr_text"]) or "review"
        if new != row["label"]:
            old_file = Path(row["file"])
            new_file = Path(new) / old_file.name
            (out / new).mkdir(exist_ok=True)
            (out / old_file).replace(out / new_file)
            row["file"], row["label"] = new_file.as_posix(), new
            moved += 1
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Relabeled {moved} images")


def ocr_array(image: Image.Image, max_side: int = 1600) -> np.ndarray:
    """Downscale very large images; they can crash the native Paddle runtime."""
    image = image.copy()
    image.thumbnail((max_side, max_side))
    return np.array(image)


def download(url: str) -> Image.Image | None:
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=20) as response:
            return Image.open(io.BytesIO(response.read())).convert("RGB")
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/size_chart_dataset"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=500, help="Items to scan.")
    parser.add_argument("--max-other-last", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--relabel-only",
        action="store_true",
        help="Re-apply labeling rules to the existing manifest without OCR/download.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.relabel_only:
        relabel_manifest(args.out)
        return
    for name in ("size_chart", "other", "review"):
        (args.out / name).mkdir(parents=True, exist_ok=True)

    path = download_dataset_file(
        settings.dataset_repo_id, settings.dataset_filename, settings.hf_token
    )
    items = load_dataset_items(path, start=args.start, limit=args.limit)
    print(f"Scanning {len(items)} items")

    jobs = []
    for item in items:
        asin = item.get("parent_asin")
        if not asin:
            continue
        for index, image in enumerate(item.get("images") or []):
            url = image.get("hi_res") or image.get("large") or image.get("thumb")
            if url:
                # Index 0 is the main photo: labeled "other" without running OCR.
                jobs.append((asin, "main" if index == 0 else str(index), url))

    manifest = args.out / "manifest.csv"
    done: set[tuple[str, str]] = set()
    counts = {"size_chart": 0, "other": 0, "review": 0}
    other_last = 0
    if manifest.exists():  # Resume after an interrupted run (Paddle can segfault).
        with manifest.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                stem = Path(row["file"]).stem
                asin, _, position = stem.rpartition("_")
                done.add((asin, position))
                counts[row["label"]] += 1
                other_last += row["label"] == "other" and row["source"] != "main"
    # An image whose OCR segfaults leaves its key in .inflight; skip it from now on.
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

    is_new = not manifest.exists()
    with (
        manifest.open("a", newline="", encoding="utf-8") as handle,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(["file", "label", "source", "url", "ocr_text"])
        for offset in range(0, len(pending), 64):
            chunk = pending[offset : offset + 64]
            for (asin, position, url), image in zip(
                chunk, pool.map(lambda job: download(job[2]), chunk), strict=True
            ):
                if image is None:
                    continue
                label, text = "other", ""
                if position != "main":
                    inflight.write_text(f"{asin} {position}", encoding="utf-8")
                    text = extract_text_from_image(ocr_array(image)) or ""
                    inflight.unlink()
                    label = label_from_ocr(text)
                    if label == "other":
                        if other_last >= args.max_other_last:
                            continue
                        other_last += 1
                # Ambiguous images go to review/: out of training, kept for inspection.
                folder = label or "review"
                file = Path(folder) / f"{asin}_{position}.jpg"
                image.save(args.out / file, quality=92)
                writer.writerow([file.as_posix(), folder, position, url, text])
                handle.flush()
                counts[folder] += 1

    print(counts)
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
