"""Fine-tune an image classifier to separate size-chart images from other images."""

import argparse
import copy
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Folder containing size_chart/ and other/ subfolders.",
    )
    parser.add_argument("--output", type=Path, default=Path("models/size-chart-swin"))
    parser.add_argument(
        "--model",
        default="microsoft/swin-tiny-patch4-window7-224",
        help="Hugging Face image classification model.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--max-negative-ratio",
        type=float,
        default=None,
        help="Cap 'other' images in the TRAIN split at this multiple of size_chart "
        "images (speeds up CPU training). Validation/test keep natural proportions.",
    )
    return parser.parse_args()


class LabeledImageDataset(Dataset):
    def __init__(
        self,
        base_dataset,
        indices: list[int],
        label_map: dict[str, int],
        train: bool,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = indices
        self.label_map = label_map
        self.train = train
        self.augment = transforms.Compose(
            [
                transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[Image.Image, int]:
        image_path, source_label = self.base_dataset.samples[self.indices[position]]
        image = Image.open(image_path).convert("RGB")
        if self.train:
            image = self.augment(image)
        label_name = self.base_dataset.classes[source_label]
        return image, self.label_map[label_name]


def stratified_split(
    base_dataset,
    label_map: dict[str, int],
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> tuple[list[int], list[int], list[int]]:
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("--val-ratio and --test-ratio must sum to less than 1.")

    indices_by_label: dict[int, list[int]] = defaultdict(list)
    for index, (_, source_label) in enumerate(base_dataset.samples):
        label_name = base_dataset.classes[source_label]
        indices_by_label[label_map[label_name]].append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for label_indices in indices_by_label.values():
        if len(label_indices) < 3:
            raise ValueError(
                "Each class needs at least 3 images for train/validation/test splitting."
            )
        rng.shuffle(label_indices)
        test_count = max(1, round(len(label_indices) * test_ratio))
        val_count = max(1, round(len(label_indices) * val_ratio))
        test_count = min(test_count, len(label_indices) - 2)
        val_count = min(val_count, len(label_indices) - test_count - 1)

        test_indices.extend(label_indices[:test_count])
        val_indices.extend(label_indices[test_count : test_count + val_count])
        train_indices.extend(label_indices[test_count + val_count :])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)
    return train_indices, val_indices, test_indices


def collate_fn(processor):
    def collate(items):
        images, labels = zip(*items, strict=True)
        inputs = processor(images=list(images), return_tensors="pt")
        inputs["labels"] = torch.tensor(labels, dtype=torch.long)
        return inputs

    return collate


def confusion_metrics(confusion: torch.Tensor) -> dict[str, float]:
    tp = confusion.diag()
    predicted = confusion.sum(dim=0)
    actual = confusion.sum(dim=1)
    precision = tp / predicted.clamp_min(1)
    recall = tp / actual.clamp_min(1)
    f1 = (2 * precision * recall / (precision + recall).clamp_min(1e-12)).mean()
    accuracy = tp.sum() / confusion.sum().clamp_min(1)
    return {
        "accuracy": float(accuracy),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "macro_f1": float(f1),
    }


@torch.no_grad()
def evaluate(
    model,
    data_loader: DataLoader,
    device: torch.device,
    threshold: float,
) -> tuple[dict[str, float], torch.Tensor]:
    model.eval()
    confusion = torch.zeros((2, 2), dtype=torch.long)

    for batch in data_loader:
        labels = batch.pop("labels").to(device)
        inputs = {key: value.to(device) for key, value in batch.items()}
        probabilities = model(**inputs).logits.softmax(dim=-1)
        predictions = (probabilities[:, 1] >= threshold).long()
        for actual, predicted in zip(labels.cpu(), predictions.cpu(), strict=True):
            confusion[actual, predicted] += 1

    return confusion_metrics(confusion), confusion


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if not args.data_dir.is_dir():
        raise ValueError(f"Data directory does not exist: {args.data_dir}")

    base_dataset = datasets.ImageFolder(args.data_dir)
    if set(base_dataset.classes) != {"other", "size_chart"}:
        raise ValueError(
            "Data folder must contain exactly 'other' and 'size_chart' subfolders."
        )
    if len(base_dataset) < 6:
        raise ValueError("Provide at least 3 labeled images per class.")

    label_map = {"other": 0, "size_chart": 1}
    train_indices, val_indices, test_indices = stratified_split(
        base_dataset,
        label_map,
        args.seed,
        args.val_ratio,
        args.test_ratio,
    )

    if args.max_negative_ratio is not None:
        positives = [
            i
            for i in train_indices
            if base_dataset.classes[base_dataset.samples[i][1]] == "size_chart"
        ]
        negatives = [i for i in train_indices if i not in set(positives)]
        # Files named hard_* are look-alike negatives: always keep them first.
        negatives.sort(
            key=lambda i: not Path(base_dataset.samples[i][0]).name.startswith("hard_")
        )
        keep = int(len(positives) * args.max_negative_ratio)
        train_indices = positives + negatives[:keep]
        random.Random(args.seed).shuffle(train_indices)

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForImageClassification.from_pretrained(
        args.model,
        num_labels=2,
        ignore_mismatched_sizes=True,
        id2label={0: "other", 1: "size_chart"},
        label2id={"other": 0, "size_chart": 1},
    )

    train_dataset = LabeledImageDataset(
        base_dataset, train_indices, label_map, train=True
    )
    val_dataset = LabeledImageDataset(base_dataset, val_indices, label_map, train=False)
    test_dataset = LabeledImageDataset(
        base_dataset, test_indices, label_map, train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn(processor),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn(processor),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn(processor),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    train_source_labels = [
        base_dataset.classes[base_dataset.samples[index][1]] for index in train_indices
    ]
    train_counts = {
        name: train_source_labels.count(name) for name in ("other", "size_chart")
    }
    class_weights = torch.tensor(
        [
            len(train_indices) / (2 * train_counts["other"]),
            len(train_indices) / (2 * train_counts["size_chart"]),
        ],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    print(
        f"Device: {device}; train={len(train_indices)}, "
        f"validation={len(val_indices)}, test={len(test_indices)}"
    )

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        val_metrics, _ = evaluate(model, val_loader, device, args.threshold)
        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"loss={running_loss / max(len(train_loader), 1):.4f} "
            f"val_accuracy={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_metrics, test_confusion = evaluate(model, test_loader, device, args.threshold)
    print(
        json.dumps(
            {"test": test_metrics, "confusion": test_confusion.tolist()},
            indent=2,
        )
    )

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    (args.output / "training_metrics.json").write_text(
        json.dumps(
            {
                "test": test_metrics,
                "confusion_matrix": test_confusion.tolist(),
                "threshold": args.threshold,
                "train_size": len(train_indices),
                "validation_size": len(val_indices),
                "test_size": len(test_indices),
                "model": args.model,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved trained classifier to {args.output}")


if __name__ == "__main__":
    main()
