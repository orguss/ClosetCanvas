"""OCR-audit the images saved by ``score_images.py``.

Runs PaddleOCR on the flagged, borderline and low-score samples, applies the strict
labeling rule and a looser verification rule, and appends one row per image to
``ocr_check.csv``. Resumable: Paddle can segfault natively, so the image being read is
recorded in ``.inflight`` and skipped on the next run.
"""

import argparse
import csv
import re
from pathlib import Path

from PIL import Image
from scripts.build_size_chart_dataset import (
    NON_CLOTHING,
    label_from_ocr,
    ocr_array,
    score_text,
)

from app.services.ocr import extract_text_from_image

FOOT = re.compile(r"\b(?:foot|feet|instep|footwear|shoe|shoes)\b", re.I)


def loose_chart(text: str) -> bool:
    """Looser than the labeling rule: the classifier already judged the picture."""
    _, measures, numbers = score_text(text)
    return (
        measures >= 3
        and numbers >= 12
        and not NON_CLOTHING.search(text)
        and not FOOT.search(text)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/score5000"))
    args = parser.parse_args()

    check = args.data / "ocr_check.csv"
    inflight = args.data / ".inflight"
    bad = args.data / "bad_images.txt"
    if inflight.exists():
        with bad.open("a", encoding="utf-8") as handle:
            handle.write(inflight.read_text(encoding="utf-8").strip() + "\n")
        inflight.unlink()
    skip = set(bad.read_text(encoding="utf-8").splitlines()) if bad.exists() else set()
    done: set[str] = set()
    if check.exists():
        with check.open(encoding="utf-8", newline="") as handle:
            done = {row["file"] for row in csv.DictReader(handle)}

    with (args.data / "scores.csv").open(encoding="utf-8", newline="") as handle:
        todo = [r for r in csv.DictReader(handle) if r["file"]]
    todo = [r for r in todo if r["file"] not in done and r["file"] not in skip]
    print(f"{len(done)} done, {len(skip)} skipped as crashers, {len(todo)} to go")

    is_new = not check.exists()
    with check.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(["file", "prob", "strict", "loose", "ocr_text"])
        for row in todo:
            inflight.write_text(row["file"], encoding="utf-8")
            with Image.open(args.data / row["file"]) as image:
                text = extract_text_from_image(ocr_array(image.convert("RGB"))) or ""
            inflight.unlink()
            writer.writerow(
                [
                    row["file"],
                    row["prob"],
                    label_from_ocr(text) == "size_chart",
                    loose_chart(text),
                    text,
                ]
            )
            handle.flush()


if __name__ == "__main__":
    main()
