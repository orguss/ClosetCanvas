"""Compare a trained size-chart classifier with OCR-rule labels from a manifest.

Reads ``<data>/manifest.csv`` written by ``build_size_chart_dataset.py`` (run on items
the model never trained on), scores every labeled image, and reports agreement plus
the images where the two disagree so they can be inspected by hand.
Rows labeled ``review`` (ambiguous or non-clothing tables) are excluded from metrics.
"""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with (args.data / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForImageClassification.from_pretrained(args.model).eval()

    scored = []
    for row in rows:
        image = Image.open(args.data / row["file"]).convert("RGB")
        with torch.no_grad():
            inputs = processor(images=image, return_tensors="pt")
            row["prob"] = model(**inputs).logits.softmax(dim=-1)[0, 1].item()
        scored.append(row)

    out = args.data / "scored.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*rows[0].keys()])
        writer.writeheader()
        writer.writerows(scored)

    labeled = [r for r in scored if r["label"] in ("size_chart", "other")]
    tp = sum(
        r["label"] == "size_chart" and r["prob"] >= args.threshold for r in labeled
    )
    fn = sum(r["label"] == "size_chart" and r["prob"] < args.threshold for r in labeled)
    fp = sum(r["label"] == "other" and r["prob"] >= args.threshold for r in labeled)
    tn = len(labeled) - tp - fn - fp
    print(f"images scored: {len(scored)} (labeled {len(labeled)})")
    print(f"TP={tp} FN={fn} FP={fp} TN={tn}")
    print(
        f"chart recall={tp / max(tp + fn, 1):.3f} precision={tp / max(tp + fp, 1):.3f}"
    )

    review = [r for r in scored if r["label"] == "review"]
    print(
        f"review images the model would flag as charts: "
        f"{sum(r['prob'] >= args.threshold for r in review)}/{len(review)}"
    )
    print("Scores saved to", out)


if __name__ == "__main__":
    main()
