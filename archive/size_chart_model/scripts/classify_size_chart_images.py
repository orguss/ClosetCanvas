"""Run a trained size-chart classifier over a folder of images."""

import argparse
import shutil
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_dir():
        raise ValueError(f"Input folder does not exist: {args.input}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForImageClassification.from_pretrained(args.model).to(device)
    model.eval()

    size_chart_dir = args.output / "size_chart"
    other_dir = args.output / "other"
    review_dir = args.output / "review"
    size_chart_dir.mkdir(parents=True, exist_ok=True)
    other_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    image_suffixes = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    for image_path in sorted(args.input.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in image_suffixes:
            continue

        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            probability = model(**inputs).logits.softmax(dim=-1)[0, 1].item()

        relative_path = image_path.relative_to(args.input)
        if probability >= args.threshold:
            destination = size_chart_dir / relative_path
        elif probability <= 1 - args.threshold:
            destination = other_dir / relative_path
        else:
            destination = review_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, destination)
        print(f"{image_path.name}: size_chart={probability:.3f}")


if __name__ == "__main__":
    main()
