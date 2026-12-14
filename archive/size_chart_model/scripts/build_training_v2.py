"""Assemble a second-round training set that includes hard negatives.

Positives: OCR-labeled charts from earlier builds plus audited model-flagged images that
passed the strict OCR rule. Hard negatives (files prefixed ``hard_``): look-alike tables
for footwear/jewelry/watches and flagged images with no measurement vocabulary at all
(bags, ads, notices). Hard negatives are selected by rule, never by "failed the loose
check", because roughly one in five of those are real clothing charts.
"""

import csv
import shutil
from pathlib import Path

from scripts.build_size_chart_dataset import NON_CLOTHING, score_text
from scripts.check_scored_images import FOOT

OUT = Path("data/train_v2")


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def copy(src: Path, label: str, prefix: str = "") -> bool:
    dest = OUT / label / f"{prefix}{src.parent.parent.name}_{src.name}"
    shutil.copy2(src, dest)
    return True


def is_non_clothing(text: str) -> bool:
    return bool(NON_CLOTHING.search(text) or FOOT.search(text))


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    for label in ("size_chart", "other"):
        (OUT / label).mkdir(parents=True)
    counts = {"pos": 0, "neg": 0, "hard": 0}

    # Round 1 labels: charts and plain negatives, plus non-clothing look-alikes.
    for build in (Path("data/build1000"), Path("data/fresh100")):
        for row in read(build / "manifest.csv"):
            src = build / row["file"]
            if row["label"] == "size_chart":
                counts["pos"] += copy(src, "size_chart")
            elif row["label"] == "other":
                counts["neg"] += copy(src, "other")
            elif row["label"] == "review" and is_non_clothing(row["ocr_text"]):
                counts["hard"] += copy(src, "other", prefix="hard_")

    # Audited 5,000-image run: strict-pass flags are positives; rule-selected flags
    # that are footwear/jewelry/watch tables or have no measurement words are hard
    # negatives. Borderline and low samples are clean negatives except real charts.
    audit = Path("data/score5000")
    for row in read(audit / "ocr_check.csv"):
        src = audit / row["file"]
        text = row["ocr_text"]
        sizes, measures, _ = score_text(text)
        if row["file"].startswith("flagged"):
            if row["strict"] == "True":
                counts["pos"] += copy(src, "size_chart")
            elif is_non_clothing(text) or (measures == 0 and sizes < 2):
                counts["hard"] += copy(src, "other", prefix="hard_")
        elif row["loose"] != "True":
            counts["neg"] += copy(src, "other")

    print(counts)


if __name__ == "__main__":
    main()
